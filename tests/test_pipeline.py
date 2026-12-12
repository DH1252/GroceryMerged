"""Automated verification suite for GroceryMerged cleaning and SE-ResNeXt50 pipeline."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import src  # noqa: F401 - initializes ROCm MIOpen/hipBLASLt safety defaults before torch import
import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.clean_dataset import detect_symmetric_gray_letterbox
from src.dataset import (
    FitToSquare,
    GroceryCSVDataset,
    ReflectRandomRotation,
    build_eval_transforms,
    build_sqrt_sampler,
    build_train_transforms,
)
from src.eval import evaluate_model
from src.model import build_ema, build_param_groups, create_seresnext50

ROOT = Path(__file__).resolve().parent.parent
DATA_CLEAN = ROOT / "data_clean"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_clean_dataset_counts_and_raw_untouched() -> None:
    assert DATA_CLEAN.exists(), "Run `python -m src.clean_dataset` before running tests."

    # Raw dataset remains intact
    raw_train = _read_csv(ROOT / "train.csv")
    assert len(raw_train) == 15975

    tr = _read_csv(DATA_CLEAN / "train.csv")
    va = _read_csv(DATA_CLEAN / "val.csv")
    te = _read_csv(DATA_CLEAN / "test.csv")
    classes = _read_csv(DATA_CLEAN / "classes.csv")

    assert len(classes) == 104
    assert len(tr) == 6923
    assert len(va) == 1978
    assert len(te) == 989

    all_rows = tr + va + te
    rel_paths = [r["rel_path"] for r in all_rows]
    assert len(set(rel_paths)) == 9890
    for r in all_rows:
        assert r.get("is_aug", "0") == "0"
        assert (DATA_CLEAN / r["rel_path"]).is_file(), f"Missing cleaned file: {r['rel_path']}"


def test_deletterbox_removed_gray_bars_and_preserved_edge_cases() -> None:
    all_rows = (
        _read_csv(DATA_CLEAN / "train.csv")
        + _read_csv(DATA_CLEAN / "val.csv")
        + _read_csv(DATA_CLEAN / "test.csv")
    )

    klasson_cropped = [r for r in all_rows if r["source"] == "klasson" and r["was_deletterboxed"] == "1"]
    assert len(klasson_cropped) == 0

    freiburg_cropped = [r for r in all_rows if r["source"] == "freiburg" and r["was_deletterboxed"] == "1"]
    assert len(freiburg_cropped) >= 2500

    # Verify all 6 single-sided non-gray border Freiburg edge cases were NOT cropped
    edge_cases = {
        "train/coffee/coffee_00059.png",
        "train/coffee/coffee_00137.png",
        "train/jam/jam_00107.png",
        "train/pasta/pasta_00094.png",
        "train/soda/soda_00071.png",
        "val/rice/rice_00020.png",
    }
    by_rel = {r["rel_path"]: r for r in all_rows}
    for ep in edge_cases:
        row = by_rel[ep]
        assert row["was_deletterboxed"] == "0", f"Edge case was mistakenly cropped: {ep}"
        assert (int(row["clean_w"]), int(row["clean_h"])) == (224, 224)

    # Verify zero residual symmetric gray letterboxes remain across all 4,469 Freiburg images
    residual = []
    for r in all_rows:
        if r["source"] == "freiburg":
            with Image.open(DATA_CLEAN / r["rel_path"]) as im:
                arr = np.asarray(im.convert("RGB"))
            _, still_has_bars = detect_symmetric_gray_letterbox(arr)
            if still_has_bars:
                residual.append(r["rel_path"])
    assert len(residual) == 0, f"Residual letterbox bars found: {residual[:5]}"


def test_store_disjoint_split_invariants() -> None:
    sd = DATA_CLEAN / "splits_store_disjoint"
    kt = _read_csv(sd / "klasson_train.csv")
    kv = _read_csv(sd / "klasson_val.csv")
    ke = _read_csv(sd / "klasson_test.csv")

    assert len(kt) + len(kv) + len(ke) == 5421
    assert len({r["rel_path"] for r in kt} & {r["rel_path"] for r in kv}) == 0
    assert len({r["rel_path"] for r in kt + kv} & {r["rel_path"] for r in ke}) == 0

    assert all(r["orig_split"] == "test" for r in ke)
    assert all(r["orig_split"] in ("train", "val") for r in kt + kv)

    assert len({r["label"] for r in kt}) == 81
    assert len({r["label"] for r in kv}) == 81
    assert len({r["label"] for r in ke}) == 81

    mt = _read_csv(sd / "merged_train.csv")
    mv = _read_csv(sd / "merged_val.csv")
    me = _read_csv(sd / "merged_test.csv")
    assert len(mt) + len(mv) + len(me) == 9890
    assert len({r["rel_path"] for r in mt} & {r["rel_path"] for r in mv}) == 0
    assert len({r["rel_path"] for r in mt + mv} & {r["rel_path"] for r in me}) == 0
    assert len({r["label"] for r in mt}) == 104
    assert len({r["label"] for r in mv}) == 104
    assert len({r["label"] for r in me}) == 104


def test_reflect_rotation_no_black_corners() -> None:
    arr = np.full((224, 224, 3), [200, 120, 60], dtype=np.uint8)
    img = Image.fromarray(arr)
    rot = ReflectRandomRotation(degrees=20.0, p=1.0)
    for _ in range(5):
        out = rot(img)
        assert out.size == (224, 224)
        out_arr = np.asarray(out)
        assert int(out_arr.min()) >= 50, "Black corner artifact detected after reflection rotation"


def test_dataset_transforms_and_sqrt_sampler() -> None:
    train_ds = GroceryCSVDataset(DATA_CLEAN, DATA_CLEAN / "train.csv", transform=build_train_transforms(256))
    val_ds = GroceryCSVDataset(DATA_CLEAN, DATA_CLEAN / "val.csv", transform=build_eval_transforms(288, "squash"))

    # Load one Klasson (.jpg) and one Freiburg (.png) image
    k_idx = next(i for i, r in enumerate(train_ds.rows) if r["source"] == "klasson")
    f_idx = next(i for i, r in enumerate(train_ds.rows) if r["source"] == "freiburg")
    x_k, y_k = train_ds[k_idx]
    x_f, y_f = train_ds[f_idx]
    assert x_k.shape == (3, 256, 256)
    assert x_f.shape == (3, 256, 256)
    assert isinstance(y_k, int) and isinstance(y_f, int)

    x_v, _ = val_ds[0]
    assert x_v.shape == (3, 288, 288)

    sampler = build_sqrt_sampler(train_ds.labels, power=0.5, seed=42)
    asp_idx = next(i for i, r in enumerate(train_ds.rows) if r["label"] == "Asparagus")
    candy_idx = next(i for i, r in enumerate(train_ds.rows) if r["label"] == "candy")
    ratio = float(sampler.weights[asp_idx] / sampler.weights[candy_idx])
    expected = math.sqrt(260.0 / 25.0)
    assert abs(ratio - expected) < 1e-4


@pytest.mark.parametrize(
    ("width", "height", "padding"),
    [(8, 3, ((2, 3), (0, 0))), (3, 8, ((0, 0), (2, 3))), (8, 8, ((0, 0), (0, 0)))],
)
def test_fit_preserves_image_and_extends_edges(
    width: int, height: int, padding: tuple[tuple[int, int], tuple[int, int]]
) -> None:
    pixels = np.arange(width * height * 3, dtype=np.uint8).reshape(height, width, 3)
    fitted = FitToSquare(8)(Image.fromarray(pixels))

    assert fitted.size == (8, 8)
    np.testing.assert_array_equal(np.asarray(fitted), np.pad(pixels, (*padding, (0, 0)), mode="edge"))


def test_fit_batches_mixed_image_shapes_at_higher_resolution(tmp_path: Path) -> None:
    Image.new("RGB", (600, 337), "red").save(tmp_path / "wide.png")
    Image.new("RGB", (10, 900), "green").save(tmp_path / "tall.jpg")
    manifest = tmp_path / "split.csv"
    manifest.write_text("rel_path,label_id\nwide.png,0\ntall.jpg,1\n", encoding="utf-8")

    for transform in (build_train_transforms(320, crop_mode="fit"), build_eval_transforms(320, "fit")):
        dataset = GroceryCSVDataset(tmp_path, manifest, transform=transform)
        images, labels = next(iter(DataLoader(dataset, batch_size=2)))
        assert images.shape == (2, 3, 320, 320)
        assert labels.tolist() == [0, 1]
        assert torch.isfinite(images).all()


def test_tied_predictions_use_the_same_winner_as_metrics() -> None:
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    loader = DataLoader(TensorDataset(torch.zeros(1, 1), torch.zeros(1, dtype=torch.long)))
    metadata = {0: {"label": "first"}, 1: {"label": "second"}}

    result = evaluate_model(
        model, loader, torch.device("cpu"), None, metadata, rows=[{"rel_path": "sample.jpg"}]
    )

    assert result["summary"]["top1"] == 1.0
    assert result["predictions"][0]["pred_label"] == "first"
    assert result["predictions"][0]["top2_label"] == "second"
    assert result["predictions"][0]["correct"] == 1


def test_model_param_groups_and_step() -> None:
    model = create_seresnext50(pretrained=False, num_classes=104, drop_rate=0.2, drop_path_rate=0.1)
    groups = build_param_groups(model, lr=1.5e-4, head_lr_mult=10.0, weight_decay=1e-2)

    all_grouped = [p for g in groups for p in g["params"]]
    all_trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(all_grouped) == len(all_trainable)
    assert len({id(p) for p in all_grouped}) == len(all_trainable)

    by_name = {g["name"]: g for g in groups}
    assert by_name["head_decay"]["lr"] == pytest.approx(1.5e-3)
    assert by_name["backbone_decay"]["lr"] == pytest.approx(1.5e-4)
    assert by_name["backbone_no_decay"]["weight_decay"] == 0.0
    assert by_name["head_no_decay"]["weight_decay"] == 0.0
    for p in by_name["backbone_no_decay"]["params"] + by_name["head_no_decay"]["params"]:
        assert p.ndim <= 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    ema = build_ema(model, decay=0.995, device=device)
    opt = torch.optim.AdamW(groups)

    x = torch.randn(4, 3, 256, 256, device=device)
    y = torch.randint(0, 104, (4,), device=device)
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
    else:
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)

    assert logits.shape == (4, 104)
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    opt.step()
    ema.update(model)
