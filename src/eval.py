"""Standalone evaluation and diagnostic suite for GroceryMerged SE-ResNeXt50."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

# Apply AMD ROCm RX 9070 (gfx1201) stability defaults before importing torch.
_DEFAULT_CACHE = Path(__file__).resolve().parent.parent / ".cache"
_MIOPEN_CACHE = _DEFAULT_CACHE / "miopen"
_MIOPEN_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", str(_MIOPEN_CACHE))
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", str(_MIOPEN_CACHE))
if (_DEFAULT_CACHE / "huggingface").exists():
    os.environ.setdefault("HF_HOME", str(_DEFAULT_CACHE / "huggingface"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_recall_fscore_support, recall_score
from torch.utils.data import DataLoader

from src.dataset import (
    EVAL_CROP_MODES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    GroceryCSVDataset,
    build_eval_transforms,
    load_classes_metadata,
)
from src.experiment import file_sha256, reserve_eval_prefix, snapshot_data, utc_now
from src.model import DEFAULT_MODEL_NAME, create_seresnext50


def resolve_amp_dtype(amp_mode: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or amp_mode == "none":
        return None
    if amp_mode == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if amp_mode == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported amp_mode: {amp_mode!r}")


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    classes_meta: dict[int, dict[str, str]],
    tta: bool = False,
    rows: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Evaluate a classification model and compute rich granular diagnostics."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0

    target_bs = loader.batch_size
    for images, targets in loader:
        orig_bs = int(targets.size(0))
        images = images.to(device, non_blocking=False)
        targets = targets.to(device, non_blocking=False)

        # Pad final remainder batch to target_bs on CUDA/ROCm to avoid MIOpen
        # recompiling kernels for odd batch sizes (mathematically identical in eval()).
        pad_n = 0
        if device.type == "cuda" and target_bs is not None and 0 < orig_bs < target_bs:
            pad_n = target_bs - orig_bs
            images_in = F.pad(images, (0, 0, 0, 0, 0, 0, 0, pad_n))
        else:
            images_in = images

        amp_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with amp_ctx:
            logits = model(images_in)[:orig_bs]
            if tta:
                logits_flip = model(torch.flip(images_in, dims=[-1]))[:orig_bs]
                probs = 0.5 * (F.softmax(logits.float(), dim=1) + F.softmax(logits_flip.float(), dim=1))
                loss = F.nll_loss(torch.log(probs.clamp_min(1e-12)), targets, reduction="sum")
            else:
                probs = F.softmax(logits.float(), dim=1)
                loss = F.cross_entropy(logits.float(), targets, reduction="sum")

        total_loss += float(loss.item())
        total_samples += int(targets.size(0))
        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    probs_all = np.concatenate(all_probs, axis=0)
    y_pred = probs_all.argmax(axis=1)

    num_classes = probs_all.shape[1]
    top5_k = min(5, num_classes)
    top5_preds = np.argpartition(probs_all, -top5_k, axis=1)[:, -top5_k:]
    top5_correct = np.any(top5_preds == y_true[:, None], axis=1)

    present_labels = sorted(set(int(x) for x in y_true))
    top1 = float((y_pred == y_true).mean())
    top5 = float(top5_correct.mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0))

    # Per-class precision / recall / F1 / support
    prec, rec, f1s, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )
    per_class: list[dict[str, Any]] = []
    for cid in range(num_classes):
        meta = classes_meta.get(cid, {"label": str(cid), "source": "unknown", "coarse": "unknown"})
        mask = y_true == cid
        correct_c = int((y_pred[mask] == cid).sum()) if mask.any() else 0
        per_class.append(
            {
                "label_id": cid,
                "label": meta["label"],
                "source": meta.get("source", "unknown"),
                "coarse": meta.get("coarse", "unknown"),
                "support": int(sup[cid]),
                "correct": correct_c,
                "precision": round(float(prec[cid]), 4),
                "recall": round(float(rec[cid]), 4),
                "f1": round(float(f1s[cid]), 4),
            }
        )

    def _group_breakdown(field: str) -> dict[str, dict[str, Any]]:
        groups = sorted({classes_meta[cid].get(field, "unknown") for cid in present_labels if cid in classes_meta})
        out: dict[str, dict[str, Any]] = {}
        for g in groups:
            g_cids = [cid for cid in present_labels if classes_meta.get(cid, {}).get(field) == g]
            g_set = set(g_cids)
            mask = np.array([int(y) in g_set for y in y_true], dtype=bool)
            if not mask.any():
                continue
            g_top1 = float((y_pred[mask] == y_true[mask]).mean())
            g_top5 = float(top5_correct[mask].mean())
            g_macro_f1 = float(np.mean([f1s[cid] for cid in g_cids]))
            g_macro_rec = float(np.mean([rec[cid] for cid in g_cids]))
            out[g] = {
                "n_samples": int(mask.sum()),
                "n_classes": len(g_cids),
                "top1": round(g_top1, 4),
                "top5": round(g_top5, 4),
                "macro_f1": round(g_macro_f1, 4),
                "macro_recall": round(g_macro_rec, 4),
            }
        return out

    # Worst-performing classes (with support > 0)
    supported_classes = [c for c in per_class if c["support"] > 0]
    worst_classes = sorted(supported_classes, key=lambda c: (c["f1"], c["recall"], c["label"]))[:15]

    # Top confusion pairs
    conf_counter: Counter[tuple[int, int]] = Counter()
    for yt, yp in zip(y_true.tolist(), y_pred.tolist()):
        if yt != yp:
            conf_counter[(yt, yp)] += 1
    top_confusions = []
    for (yt, yp), cnt in conf_counter.most_common(20):
        mt = classes_meta.get(yt, {"label": str(yt), "source": "unknown"})
        mp = classes_meta.get(yp, {"label": str(yp), "source": "unknown"})
        top_confusions.append(
            {
                "true_label": mt["label"],
                "pred_label": mp["label"],
                "count": cnt,
                "true_source": mt.get("source", "unknown"),
                "pred_source": mp.get("source", "unknown"),
            }
        )

    predictions: list[dict[str, Any]] = []
    if rows is not None and len(rows) == len(y_true):
        top2_idx = np.argsort(probs_all, axis=1)[:, -2:][:, ::-1]
        for idx, row in enumerate(rows):
            # Use the same winner and tie break as the aggregate metrics.
            p1 = int(y_pred[idx])
            first = int(top2_idx[idx, 0])
            p2 = int(top2_idx[idx, 1]) if num_classes > 1 and first == p1 else first
            predictions.append(
                {
                    "rel_path": row["rel_path"],
                    "source": row.get("source", ""),
                    "coarse": row.get("coarse", ""),
                    "orig_split": row.get("orig_split", ""),
                    "orig_file": row.get("orig_file", ""),
                    "true_label_id": int(y_true[idx]),
                    "true_label": classes_meta.get(int(y_true[idx]), {}).get("label", str(y_true[idx])),
                    "pred_label_id": p1,
                    "pred_label": classes_meta.get(p1, {}).get("label", str(p1)),
                    "correct": int(p1 == int(y_true[idx])),
                    "confidence": round(float(probs_all[idx, p1]), 5),
                    "top2_label": classes_meta.get(p2, {}).get("label", str(p2)),
                    "top2_confidence": round(float(probs_all[idx, p2]), 5),
                }
            )

    summary = {
        "n_samples": total_samples,
        "n_classes_present": len(present_labels),
        "tta": tta,
        "loss": round(total_loss / max(1, total_samples), 5),
        "top1": round(top1, 4),
        "top5": round(top5, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_recall": round(macro_recall, 4),
        "by_source": _group_breakdown("source"),
        "by_coarse": _group_breakdown("coarse"),
        "worst_15_classes": worst_classes,
        "top_20_confusions": top_confusions,
    }
    return {
        "summary": summary,
        "per_class": per_class,
        "top_confusions": top_confusions,
        "predictions": predictions,
    }


def save_eval_outputs(
    result: dict[str, Any],
    out_dir: Path,
    prefix: str = "eval",
    *,
    run: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(result["summary"], f, indent=2)

    if result["per_class"]:
        with open(out_dir / f"{prefix}_per_class.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(result["per_class"][0].keys()))
            writer.writeheader()
            writer.writerows(result["per_class"])

    with open(out_dir / f"{prefix}_top_confusions.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["true_label", "pred_label", "count", "true_source", "pred_source"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["top_confusions"])

    if result["predictions"]:
        with open(out_dir / f"{prefix}_predictions.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(result["predictions"][0].keys()))
            writer.writeheader()
            writer.writerows(result["predictions"])

    if run is not None:
        record_path = out_dir / f"{prefix}_run.json"
        temporary_path = record_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps({**run, "status": "complete", "completed_at_utc": utc_now()}, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(record_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained SE-ResNeXt50 checkpoint.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data_clean"))
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--csv", type=Path, default=None, help="Explicit split CSV path (overrides --split)")
    p.add_argument("--classes-csv", type=Path, default=None)
    p.add_argument("--eval-img-size", type=int, default=None)
    p.add_argument("--eval-crop-mode", choices=EVAL_CROP_MODES)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--tta", action="store_true", help="Enable horizontal-flip TTA")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--prefix", type=str, default=None)
    p.add_argument("--note", default="", help="Describe the dataset or setting being tested.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    started_at = utc_now()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_sha256 = file_sha256(args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})

    model_name = cfg.get("model", DEFAULT_MODEL_NAME)
    num_classes = int(cfg.get("num_classes", 104))
    eval_img_size = int(args.eval_img_size or cfg.get("eval_img_size", 288))
    eval_crop_mode = args.eval_crop_mode or cfg.get("eval_crop_mode", "squash")
    mean = tuple(cfg.get("norm_mean", IMAGENET_MEAN))
    std = tuple(cfg.get("norm_std", IMAGENET_STD))

    csv_path = args.csv if args.csv is not None else (args.data_dir / f"{args.split}.csv")
    classes_csv = args.classes_csv if args.classes_csv is not None else (args.data_dir / "classes.csv")
    classes_meta = load_classes_metadata(classes_csv)

    transform = build_eval_transforms(
        img_size=eval_img_size,
        crop_mode=eval_crop_mode,
        mean=mean,
        std=std,
    )
    ds = GroceryCSVDataset(args.data_dir, csv_path, transform=transform, only_originals=True)
    out_dir = args.output_dir if args.output_dir is not None else args.checkpoint.parent
    prefix = reserve_eval_prefix(out_dir, args.prefix or f"eval_{csv_path.stem}{'_tta' if args.tta else ''}")
    dataset = snapshot_data(args.data_dir, csv_path, classes_csv, ds.rows, out_dir / f"{prefix}_data.csv")
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(args.pin_memory and device.type == "cuda"),
    )

    model = create_seresnext50(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
        drop_rate=0.0,
        drop_path_rate=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    amp_dtype = resolve_amp_dtype(args.amp, device)
    result = evaluate_model(
        model=model,
        loader=loader,
        device=device,
        amp_dtype=amp_dtype,
        classes_meta=classes_meta,
        tta=args.tta,
        rows=ds.rows,
    )

    run = {
        "note": args.note,
        "started_at_utc": started_at,
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": checkpoint_sha256,
            "epoch": ckpt.get("epoch"),
            "weight_source": ckpt.get("best_source"),
        },
        "checkpoint_config": cfg,
        "dataset": dataset,
        "settings": {
            "model": model_name,
            "eval_img_size": eval_img_size,
            "eval_crop_mode": eval_crop_mode,
            "norm_mean": mean,
            "norm_std": std,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "pin_memory": args.pin_memory and device.type == "cuda",
            "amp_requested": args.amp,
            "amp_resolved": str(amp_dtype),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
            "tta": args.tta,
        },
    }
    save_eval_outputs(result, out_dir=out_dir, prefix=prefix, run=run)
    print(f"Saved evaluation as {out_dir / prefix}", file=sys.stderr)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
