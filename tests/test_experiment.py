from __future__ import annotations

import csv
import json
from pathlib import Path

from src.compare_runs import Evaluation, compare
from src.experiment import archive_training_reports, reserve_eval_prefix, reserve_run_dir, snapshot_data


def test_snapshot_detects_a_replaced_image(tmp_path: Path) -> None:
    manifest, classes = tmp_path / "test.csv", tmp_path / "classes.csv"
    manifest.write_text("rel_path,source\ntest.png,klasson\n", encoding="utf-8")
    classes.write_text("label_id,label\n0,apple\n", encoding="utf-8")
    image = tmp_path / "test.png"
    image.write_bytes(b"original")
    rows = [{"rel_path": "test.png", "source": "klasson"}]
    original = snapshot_data(tmp_path, manifest, classes, rows, tmp_path / "original.csv")
    image.write_bytes(b"replacement")
    updated = snapshot_data(tmp_path, manifest, classes, rows, tmp_path / "updated.csv")

    assert original["manifest_sha256"] == updated["manifest_sha256"]
    assert original["images_sha256"] != updated["images_sha256"]
    assert original["snapshot_sha256"] != updated["snapshot_sha256"]


def test_run_names_and_resuming_preserve_existing_reports(tmp_path: Path) -> None:
    requested = tmp_path / "run"
    assert reserve_run_dir(requested) == requested
    (requested / "final_report.json").write_text("{}", encoding="utf-8")
    (requested / "test_std_predictions.csv").write_text("rel_path\ntest.png\n", encoding="utf-8")
    archive_training_reports(requested)

    assert reserve_run_dir(requested) != requested
    assert (requested / "previous_reports" / "test_std_predictions.csv").is_file()
    assert reserve_eval_prefix(requested, "eval_test") == "eval_test"
    assert reserve_eval_prefix(requested, "eval_test") == "eval_test_2"


def test_compare_matches_originals_and_flags_test_set_changes(tmp_path: Path) -> None:
    def save(name: str, rows: list[tuple[str, str, str, str, str]], img_size: int) -> Evaluation:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "test_std_summary.json").write_text(json.dumps({"top1": 2 / 3}), encoding="utf-8")
        (directory / "test_std_run.json").write_text(
            json.dumps({"settings": {"eval_img_size": img_size}, "dataset": {"snapshot_csv": "test_data.csv"}}),
            encoding="utf-8",
        )
        with (directory / "test_std_predictions.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["source", "orig_split", "orig_file", "rel_path", "true_label", "pred_label"])
            writer.writerows(("klasson", "test", original, path, label, pred) for original, path, label, pred, _ in rows)
        with (directory / "test_data.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["rel_path", "image_sha256"])
            writer.writerows((path, digest) for _, path, _, _, digest in rows)
        return Evaluation.load(directory / "test_std")

    baseline = save("baseline", [
        ("a.jpg", "test/a.jpg", "apple", "tea", "raw_a"),
        ("b.jpg", "test/b.jpg", "tea", "tea", "raw_b"),
        ("c.jpg", "test/c.jpg", "juice", "juice", "raw_c"),
    ], 288)
    candidate = save("candidate", [
        ("a.jpg", "test/a.png", "apple", "apple", "cropped_a"),
        ("b.jpg", "test/b.jpg", "tea", "apple", "raw_b"),
        ("d.jpg", "test/d.jpg", "water", "water", "raw_d"),
    ], 320)

    report, rows = compare(baseline, candidate)

    assert report["evaluation_settings_changes"]["eval_img_size"] == {"before": 288, "after": 320}
    assert report["prediction_changes"] == {"added": 1, "fixed": 1, "regressed": 1, "removed": 1}
    assert report["shared_samples_with_same_label"] == 2
    assert report["matched_images_with_different_bytes"] == 1
    assert report["matched_images_with_different_paths"] == 1
    assert report["reported_metrics"]["top1"]["change_percentage_points"] is None
    assert report["top1_on_shared_samples"]["change_percentage_points"] == 0
    assert next(row for row in rows if row["change"] == "fixed")["image_changed"] is True
