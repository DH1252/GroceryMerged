"""Non-destructive dataset cleaner and split builder for GroceryMerged.

Actions performed:
1. Filters train.csv to original images only (is_aug == 0), dropping the 9,052
   offline-augmented images that carry black rotation-corner artifacts.
2. Strips exact symmetric RGB(128, 128, 128) letterbox bars from Freiburg
   originals (lossless PNG output) while copying all non-letterboxed images
   verbatim (zero recompression).
3. Writes cleaned CSVs (with crop audit columns) to data_clean/.
4. Builds secondary store-disjoint splits in data_clean/splits_store_disjoint/
   using Klasson's orig_split (holding out orig_split == 'test' as unseen-store
   test and stratified-splitting orig_split in {'train', 'val'} 85/15).
5. Saves a JSON audit report and a before/after visual verification contact sheet.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit


TARGET_GRAY = np.array([128, 128, 128], dtype=np.int16)


def detect_symmetric_gray_letterbox(
    rgb_arr: np.ndarray,
    target_rgb: np.ndarray = TARGET_GRAY,
    tol: int = 2,
    min_bar: int = 3,
    max_asym: int = 3,
    min_remaining: int = 64,
) -> tuple[tuple[int, int, int, int], bool]:
    """Detect symmetric uniform gray letterbox bars on opposing image edges.

    Returns ((x0, y0, x1, y1), was_cropped). Only crops opposing edges that are
    both >= min_bar pixels thick, within max_asym pixels of each other, and
    uniformly within +-tol of RGB(128, 128, 128).
    """
    h, w, _ = rgb_arr.shape
    diff = np.abs(rgb_arr.astype(np.int16) - target_rgb)
    is_gray = np.all(diff <= tol, axis=2)  # (H, W)

    row_is_gray = np.all(is_gray, axis=1)
    col_is_gray = np.all(is_gray, axis=0)

    top = 0
    while top < h // 2 and row_is_gray[top]:
        top += 1
    bot = 0
    while bot < h // 2 and row_is_gray[h - 1 - bot]:
        bot += 1

    left = 0
    while left < w // 2 and col_is_gray[left]:
        left += 1
    right = 0
    while right < w // 2 and col_is_gray[w - 1 - right]:
        right += 1

    y0, y1 = 0, h
    if top >= min_bar and bot >= min_bar and abs(top - bot) <= max_asym and (h - top - bot) >= min_remaining:
        y0, y1 = top, h - bot

    x0, x1 = 0, w
    if left >= min_bar and right >= min_bar and abs(left - right) <= max_asym and (w - left - right) >= min_remaining:
        x0, x1 = left, w - right

    was_cropped = (x0, y0, x1, y1) != (0, 0, w, h)
    return (x0, y0, x1, y1), was_cropped


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _process_one_image(
    args: tuple[Path, Path, str, dict[str, str]]
) -> dict[str, Any]:
    raw_dir, out_dir, split, row = args
    rel_path = row["rel_path"]
    src_path = raw_dir / rel_path
    dst_path = out_dir / rel_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src_path) as im:
        orig_w, orig_h = im.size
        was_cropped = False
        crop_box_str = ""
        clean_w, clean_h = orig_w, orig_h

        if row["source"] == "freiburg":
            rgb = im.convert("RGB")
            arr = np.asarray(rgb)
            box, was_cropped = detect_symmetric_gray_letterbox(arr)
            if was_cropped:
                x0, y0, x1, y1 = box
                cropped = rgb.crop(box)
                clean_w, clean_h = cropped.size
                crop_box_str = f"{x0},{y0},{x1},{y1}"
                cropped.save(dst_path, format="PNG", compress_level=6)

    if not was_cropped:
        shutil.copy2(src_path, dst_path)

    return {
        "rel_path": rel_path,
        "label": row["label"],
        "label_id": int(row["label_id"]),
        "source": row["source"],
        "coarse": row["coarse"],
        "orig_split": row["orig_split"],
        "orig_file": row["orig_file"],
        "orig_w": orig_w,
        "orig_h": orig_h,
        "clean_w": clean_w,
        "clean_h": clean_h,
        "was_deletterboxed": int(was_cropped),
        "crop_box": crop_box_str,
        "_split": split,
    }


def save_before_after_grid(
    raw_dir: Path,
    out_dir: Path,
    all_cleaned: list[dict[str, Any]],
    save_path: Path,
) -> None:
    """Create a visual verification contact sheet of cropped and preserved images."""
    preferred_cropped = ["fish", "chocolate", "beans", "corn", "tea", "pasta", "nuts", "chips"]
    cropped_examples: list[dict[str, Any]] = []
    seen_labels = set()
    for lbl in preferred_cropped:
        for r in all_cleaned:
            if r["label"] == lbl and r["was_deletterboxed"] == 1 and lbl not in seen_labels:
                cropped_examples.append(r)
                seen_labels.add(lbl)
                break

    # Add 4 untouched edge/control cases (including non-gray 1-sided borders we must NOT crop)
    edge_paths = [
        "train/coffee/coffee_00059.png",
        "train/soda/soda_00071.png",
        "train/tomato_sauce/tomato_sauce_00001.png",
        "train/Alpro-Blueberry-Soyghurt/Alpro-Blueberry-Soyghurt_00001.jpg",
    ]
    by_rel = {r["rel_path"]: r for r in all_cleaned}
    untouched_examples = [by_rel[p] for p in edge_paths if p in by_rel]

    samples = cropped_examples[:8] + untouched_examples[:4]
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 2, figsize=(8, 2.4 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, r in enumerate(samples):
        raw_im = Image.open(raw_dir / r["rel_path"]).convert("RGB")
        clean_im = Image.open(out_dir / r["rel_path"]).convert("RGB")
        orig_area = r["orig_w"] * r["orig_h"]
        clean_area = r["clean_w"] * r["clean_h"]
        removed_pct = 100.0 * (1.0 - clean_area / orig_area)

        axes[idx, 0].imshow(raw_im)
        axes[idx, 0].set_title(
            f"RAW: {r['label']} ({r['orig_w']}x{r['orig_h']})", fontsize=9
        )
        axes[idx, 0].axis("off")

        status = f"CROPPED (-{removed_pct:.1f}% gray)" if r["was_deletterboxed"] else "UNTOUCHED"
        axes[idx, 1].imshow(clean_im)
        axes[idx, 1].set_title(
            f"CLEAN: {status} ({r['clean_w']}x{r['clean_h']})", fontsize=9
        )
        axes[idx, 1].axis("off")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def build_store_disjoint_splits(
    out_dir: Path,
    clean_rows_by_split: dict[str, list[dict[str, Any]]],
    classes_rows: list[dict[str, str]],
    fieldnames: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Build secondary store-disjoint splits using Klasson's orig_split."""
    sd_dir = out_dir / "splits_store_disjoint"
    sd_dir.mkdir(parents=True, exist_ok=True)

    all_clean = (
        clean_rows_by_split["train"]
        + clean_rows_by_split["val"]
        + clean_rows_by_split["test"]
    )
    klasson_all = [r for r in all_clean if r["source"] == "klasson"]
    klasson_test = [r for r in klasson_all if r["orig_split"] == "test"]
    klasson_trainval = [r for r in klasson_all if r["orig_split"] in ("train", "val")]

    y_tv = [r["label_id"] for r in klasson_trainval]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_idx, va_idx = next(splitter.split(klasson_trainval, y_tv))
    klasson_train = [klasson_trainval[i] for i in sorted(tr_idx)]
    klasson_val = [klasson_trainval[i] for i in sorted(va_idx)]

    # 1) Pure 81-class Klasson store-disjoint split (remapped label_id 0..80 + global_label_id)
    klasson_classes = [c for c in classes_rows if c["source"] == "klasson"]
    klasson_classes.sort(key=lambda c: int(c["label_id"]))
    global_to_local = {int(c["label_id"]): idx for idx, c in enumerate(klasson_classes)}

    k_class_rows = [
        {
            "label_id": idx,
            "global_label_id": int(c["label_id"]),
            "label": c["label"],
            "source": c["source"],
            "coarse": c["coarse"],
            "n_images": int(c["n_images"]),
        }
        for idx, c in enumerate(klasson_classes)
    ]
    write_csv_rows(
        sd_dir / "klasson_classes.csv",
        ["label_id", "global_label_id", "label", "source", "coarse", "n_images"],
        k_class_rows,
    )

    k_fields = ["rel_path", "label", "label_id", "global_label_id"] + [
        f for f in fieldnames if f not in ("rel_path", "label", "label_id")
    ]
    for name, subset in [
        ("klasson_train.csv", klasson_train),
        ("klasson_val.csv", klasson_val),
        ("klasson_test.csv", klasson_test),
    ]:
        remapped = []
        for r in subset:
            item = dict(r)
            item["global_label_id"] = r["label_id"]
            item["label_id"] = global_to_local[int(r["label_id"])]
            remapped.append(item)
        write_csv_rows(sd_dir / name, k_fields, remapped)

    # 2) Merged 104-class store-disjoint split (Klasson store-disjoint + Freiburg 70/20/10)
    freiburg_train = [r for r in clean_rows_by_split["train"] if r["source"] == "freiburg"]
    freiburg_val = [r for r in clean_rows_by_split["val"] if r["source"] == "freiburg"]
    freiburg_test = [r for r in clean_rows_by_split["test"] if r["source"] == "freiburg"]

    merged_train = klasson_train + freiburg_train
    merged_val = klasson_val + freiburg_val
    merged_test = klasson_test + freiburg_test

    shutil.copy2(out_dir / "classes.csv", sd_dir / "merged_classes.csv")
    write_csv_rows(sd_dir / "merged_train.csv", fieldnames, merged_train)
    write_csv_rows(sd_dir / "merged_val.csv", fieldnames, merged_val)
    write_csv_rows(sd_dir / "merged_test.csv", fieldnames, merged_test)

    return {
        "klasson_train": len(klasson_train),
        "klasson_val": len(klasson_val),
        "klasson_test": len(klasson_test),
        "klasson_val_unique_classes": len({r["label"] for r in klasson_val}),
        "klasson_test_unique_classes": len({r["label"] for r in klasson_test}),
        "merged_train": len(merged_train),
        "merged_val": len(merged_val),
        "merged_test": len(merged_test),
    }


def clean_dataset(
    raw_dir: Path,
    out_dir: Path,
    audit_dir: Path,
    seed: int = 42,
    workers: int = 8,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    classes_rows = read_csv_rows(raw_dir / "classes.csv")
    shutil.copy2(raw_dir / "classes.csv", out_dir / "classes.csv")

    tasks: list[tuple[Path, Path, str, dict[str, str]]] = []
    dropped_aug = 0
    for split in ("train", "val", "test"):
        rows = read_csv_rows(raw_dir / f"{split}.csv")
        for r in rows:
            if split == "train" and r.get("is_aug", "0") == "1":
                dropped_aug += 1
                continue
            tasks.append((raw_dir, out_dir, split, r))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_process_one_image, tasks))

    fieldnames = [
        "rel_path",
        "label",
        "label_id",
        "source",
        "coarse",
        "orig_split",
        "orig_file",
        "orig_w",
        "orig_h",
        "clean_w",
        "clean_h",
        "was_deletterboxed",
        "crop_box",
    ]

    clean_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for res in results:
        sp = res.pop("_split")
        clean_by_split[sp].append(res)

    for split in ("train", "val", "test"):
        clean_by_split[split].sort(key=lambda r: (r["label_id"], r["rel_path"]))
        write_csv_rows(out_dir / f"{split}.csv", fieldnames, clean_by_split[split])

    sd_stats = build_store_disjoint_splits(
        out_dir=out_dir,
        clean_rows_by_split=clean_by_split,
        classes_rows=classes_rows,
        fieldnames=fieldnames,
        seed=seed,
    )

    all_cleaned = clean_by_split["train"] + clean_by_split["val"] + clean_by_split["test"]
    cropped_rows = [r for r in all_cleaned if r["was_deletterboxed"] == 1]
    area_removed = [
        1.0 - (r["clean_w"] * r["clean_h"]) / (r["orig_w"] * r["orig_h"])
        for r in cropped_rows
    ]
    cropped_by_class = Counter(r["label"] for r in cropped_rows)
    cropped_by_source = Counter(r["source"] for r in cropped_rows)
    res_counter = Counter(f"{r['clean_w']}x{r['clean_h']}" for r in all_cleaned)

    report = {
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "dropped_offline_aug_images": dropped_aug,
        "clean_total_images": len(all_cleaned),
        "primary_splits": {s: len(clean_by_split[s]) for s in ("train", "val", "test")},
        "store_disjoint_splits": sd_stats,
        "deletterboxed_total": len(cropped_rows),
        "deletterboxed_by_source": dict(cropped_by_source),
        "deletterboxed_area_removed_pct": {
            "min": round(100.0 * min(area_removed), 2) if area_removed else 0.0,
            "median": round(100.0 * float(np.median(area_removed)), 2) if area_removed else 0.0,
            "mean": round(100.0 * float(np.mean(area_removed)), 2) if area_removed else 0.0,
            "max": round(100.0 * max(area_removed), 2) if area_removed else 0.0,
        },
        "deletterboxed_by_class": dict(sorted(cropped_by_class.items())),
        "top_10_clean_resolutions": res_counter.most_common(10),
    }

    with open(out_dir / "clean_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_before_after_grid(
        raw_dir=raw_dir,
        out_dir=out_dir,
        all_cleaned=all_cleaned,
        save_path=audit_dir / "deletterbox_before_after.png",
    )
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Clean GroceryMerged dataset non-destructively.")
    p.add_argument("--raw-dir", type=Path, default=Path("."))
    p.add_argument("--out-dir", type=Path, default=Path("data_clean"))
    p.add_argument("--audit-dir", type=Path, default=Path("outputs/audit"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = clean_dataset(
        raw_dir=args.raw_dir.resolve(),
        out_dir=args.out_dir.resolve(),
        audit_dir=args.audit_dir.resolve(),
        seed=args.seed,
        workers=args.workers,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
