"""Compare two saved evaluations using their settings, data, and predictions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.experiment import reserve_run_dir

ORIGINAL_ID = ("source", "orig_split", "orig_file")
METRICS = ("top1", "top5", "macro_f1", "weighted_f1", "macro_recall")
CHANGE_FIELDS = ["change", "image_changed"] + [
    f"{side}_{field}"
    for side in ("before", "after")
    for field in ("rel_path", "true_label", "pred_label", "confidence")
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@dataclass
class Evaluation:
    prefix: Path
    summary: dict[str, Any]
    run: dict[str, Any]
    config: dict[str, Any]
    predictions: list[dict[str, str]]
    image_hashes: dict[str, str]

    @classmethod
    def load(cls, prefix: Path) -> Evaluation:
        record_path = prefix.with_name(f"{prefix.name}_run.json")
        run = read_json(record_path) if record_path.exists() else {}
        if run.get("status") == "running":
            raise ValueError(f"Evaluation is incomplete: {prefix}")
        config_path = prefix.parent / "config.json"
        config = run.get("checkpoint_config")
        if config is None:
            config = read_json(config_path) if config_path.exists() else {}
        snapshot = run.get("dataset", {}).get("snapshot_csv")
        image_hashes = (
            {row["rel_path"]: row["image_sha256"] for row in read_csv(prefix.parent / snapshot)}
            if snapshot else {}
        )
        summary = read_json(prefix.with_name(f"{prefix.name}_summary.json"))
        predictions = read_csv(prefix.with_name(f"{prefix.name}_predictions.csv"))
        if summary.get("n_samples", len(predictions)) != len(predictions):
            raise ValueError(f"Prediction count does not match the evaluation summary: {prefix}")
        return cls(
            prefix,
            summary,
            run,
            config,
            predictions,
            image_hashes,
        )


def changes_between(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {
        key: {"before": before.get(key), "after": after.get(key)}
        for key in sorted(before.keys() | after.keys())
        if before.get(key) != after.get(key)
    }


def metric_change(before: float, after: float, comparable: bool = True) -> dict[str, float | None]:
    return {
        "before": before,
        "after": after,
        "change_percentage_points": round((after - before) * 100, 4) if comparable else None,
    }


def prediction_index(
    rows: list[dict[str, str]], fields: tuple[str, ...]
) -> dict[tuple[str, ...], dict[str, str]]:
    return {tuple(row.get(field, "") for field in fields): row for row in rows}


def compare(before: Evaluation, after: Evaluation) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fields = ORIGINAL_ID
    before_rows = prediction_index(before.predictions, fields)
    after_rows = prediction_index(after.predictions, fields)
    if (len(before_rows) != len(before.predictions) or len(after_rows) != len(after.predictions)
            or any(not all(key) for key in before_rows.keys() | after_rows.keys())):
        fields = ("rel_path",)
        before_rows = prediction_index(before.predictions, fields)
        after_rows = prediction_index(after.predictions, fields)
        if len(before_rows) != len(before.predictions) or len(after_rows) != len(after.predictions):
            raise ValueError("Predictions contain duplicate image paths and cannot be matched reliably.")

    counts: Counter[str] = Counter()
    changes = []
    paired = before_correct = after_correct = image_changes = moved_images = 0
    for key in sorted(before_rows.keys() | after_rows.keys()):
        old, new = before_rows.get(key, {}), after_rows.get(key, {})
        old_hash = before.image_hashes.get(old.get("rel_path", ""))
        new_hash = after.image_hashes.get(new.get("rel_path", ""))
        image_changed = old_hash != new_hash if old_hash and new_hash else None
        path_changed = bool(old and new and old["rel_path"] != new["rel_path"])
        image_changes += image_changed is True
        moved_images += path_changed
        if not old:
            change = "added"
        elif not new:
            change = "removed"
        elif old["true_label"] != new["true_label"]:
            change = "label_changed"
        else:
            paired += 1
            was_correct = old["pred_label"] == old["true_label"]
            is_correct = new["pred_label"] == new["true_label"]
            before_correct += was_correct
            after_correct += is_correct
            if was_correct != is_correct:
                change = "fixed" if is_correct else "regressed"
            elif old["pred_label"] != new["pred_label"]:
                change = "prediction_changed"
            elif image_changed:
                change = "image_changed"
            elif path_changed:
                change = "path_changed"
            else:
                change = "unchanged_prediction"
        counts[change] += 1
        if change != "unchanged_prediction":
            changes.append({
                "change": change,
                "image_changed": image_changed,
                **{
                    f"{side}_{field}": row.get(field)
                    for side, row in (("before", old), ("after", new))
                    for field in ("rel_path", "true_label", "pred_label", "confidence")
                },
            })

    same_labeled_samples = paired > 0 and paired == len(before_rows) == len(after_rows)
    config_changes = changes_between(before.config, after.config)
    data_changes = config_changes.pop("datasets", {})
    data_before, data_after = data_changes.get("before", {}) or {}, data_changes.get("after", {}) or {}
    for key in ("note", "started_at_utc"):
        config_changes.pop(key, None)
    report = {
        "before": {"prefix": str(before.prefix), "note": before.run.get("note"), "checkpoint": before.run.get("checkpoint")},
        "after": {"prefix": str(after.prefix), "note": after.run.get("note"), "checkpoint": after.run.get("checkpoint")},
        "training_config_changes": config_changes,
        "training_data_changes": {
            split: changes_between(data_before.get(split, {}), data_after.get(split, {}))
            for split in sorted(data_before.keys() | data_after.keys())
            if data_before.get(split) != data_after.get(split)
        },
        "evaluation_settings_changes": changes_between(before.run.get("settings", {}), after.run.get("settings", {})),
        "evaluation_data_changes": changes_between(before.run.get("dataset", {}), after.run.get("dataset", {})),
        "prediction_match_fields": fields,
        "same_labeled_samples": same_labeled_samples,
        "shared_samples_with_same_label": paired,
        "prediction_changes": dict(sorted(counts.items())),
        "matched_images_with_different_bytes": image_changes if before.image_hashes and after.image_hashes else None,
        "matched_images_with_different_paths": moved_images,
        "top1_on_shared_samples": metric_change(before_correct / paired, after_correct / paired) if paired else None,
        "reported_metrics": {
            metric: metric_change(before.summary[metric], after.summary[metric], same_labeled_samples)
            for metric in METRICS if metric in before.summary and metric in after.summary
        },
    }
    return report, changes


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two saved GroceryMerged evaluation prefixes.")
    parser.add_argument("before", type=Path, help="Path ending in the baseline prefix, such as outputs/run1/test_std.")
    parser.add_argument("after", type=Path, help="Path ending in the new evaluation prefix.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/comparison"))
    args = parser.parse_args()
    try:
        report, changes = compare(Evaluation.load(args.before), Evaluation.load(args.after))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    out_dir = reserve_run_dir(args.output_dir)
    (out_dir / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out_dir / "prediction_changes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CHANGE_FIELDS)
        writer.writeheader()
        writer.writerows(changes)
    print(f"Saved comparison to {out_dir}")


if __name__ == "__main__":
    main()
