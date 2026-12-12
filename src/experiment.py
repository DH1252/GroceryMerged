"""Files used to reproduce and compare GroceryMerged experiments."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2
from tempfile import mkdtemp
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def reserve_run_dir(preferred: Path) -> Path:
    """Keep the requested directory on its first use and retain earlier runs."""
    try:
        preferred.mkdir(parents=True)
    except FileExistsError:
        if not preferred.is_dir():
            raise
        return Path(mkdtemp(prefix=f"{preferred.name}-", dir=preferred.parent))
    return preferred


def archive_training_reports(out_dir: Path) -> None:
    """Keep the earlier reports when a completed run is resumed in place."""
    if not (out_dir / "final_report.json").is_file():
        return
    archive = reserve_run_dir(out_dir / "previous_reports")
    files = [
        out_dir / name
        for name in ("config.json", "history.csv", "training_curves.png", "final_report.json",
                     "train_data.csv", "val_data.csv", "test_data.csv")
    ]
    for prefix in ("val_best", "test_std", "test_tta"):
        files.extend(out_dir.glob(f"{prefix}_*.csv"))
        files.extend(out_dir.glob(f"{prefix}_*.json"))
    for path in files:
        if path.is_file():
            copy2(path, archive / path.name)


def reserve_eval_prefix(out_dir: Path, preferred: str) -> str:
    """Reserve a report name before writing any standalone evaluation files."""
    if Path(preferred).name != preferred or preferred in (".", ".."):
        raise ValueError("The evaluation prefix must be a file name.")
    out_dir.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        prefix = preferred if index == 1 else f"{preferred}_{index}"
        record = out_dir / f"{prefix}_run.json"
        if not (out_dir / f"{prefix}_summary.json").exists():
            try:
                with record.open("x", encoding="utf-8") as file:
                    json.dump({"status": "running", "started_at_utc": utc_now()}, file)
                return prefix
            except FileExistsError:
                pass
        index += 1


def snapshot_data(
    data_dir: Path,
    manifest: Path,
    classes_csv: Path,
    rows: list[dict[str, str]],
    snapshot: Path,
) -> dict[str, Any]:
    """Record exactly which manifest rows and image bytes a loader selected."""
    hashes: dict[str, str] = {}
    for row in rows:
        path = row["rel_path"]
        if path not in hashes:
            hashes[path] = file_sha256(data_dir / path)

    fields = dict.fromkeys(key for row in rows for key in row)
    fields["image_sha256"] = None
    with snapshot.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows({**row, "image_sha256": hashes[row["rel_path"]]} for row in rows)

    # Sort by path so manifest reordering changes its hash without changing the image set hash.
    image_index = json.dumps(sorted(hashes.items()), ensure_ascii=False, separators=(",", ":"))
    return {
        "data_dir": str(data_dir.resolve()),
        "manifest": str(manifest.resolve()),
        "manifest_sha256": file_sha256(manifest),
        "classes_csv": str(classes_csv.resolve()),
        "classes_sha256": file_sha256(classes_csv),
        "snapshot_csv": snapshot.name,
        "snapshot_sha256": file_sha256(snapshot),
        "images_sha256": hashlib.sha256(image_index.encode("utf-8")).hexdigest(),
        "samples": len(rows),
        "offline_augmented": sum(row.get("is_aug") == "1" for row in rows),
        "by_source": dict(sorted(Counter(row.get("source", "") for row in rows).items())),
    }
