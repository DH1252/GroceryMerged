"""Benchmark Linear Regression (Ridge) and Bayesian classifiers on GroceryMerged.

Evaluates three classical classifiers:
  1. Linear Regression (RidgeClassifier: L2 least-squares on one-hot targets)
  2. Bayesian — Gaussian Naive Bayes (diagonal Gaussian likelihood + Bayes rule)
  3. Bayesian — Shrunk LDA (full shared-covariance Gaussian generative model)

Across three feature representations on both Primary (70/20/10) and Store-Disjoint splits:
  A. Raw Pixels (32x32 RGB = 3,072d, plus PCA-256)
  B. Handcrafted Color + Spatial Grid Features (RGB/HSV histograms + 4x4 grid stats)
  C. Frozen Pretrained ConvNeXt-V2 Tiny Embeddings (768d, zero fine-tuning)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import src  # noqa: F401 - initializes ROCm safety defaults before torch import
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.dataset import GroceryCSVDataset, build_eval_transforms, load_classes_metadata
from src.model import create_seresnext50, resolve_model_norm

ROOT = Path(__file__).resolve().parent.parent
DATA_CLEAN = ROOT / "data_clean"
OUT_DIR = ROOT / "outputs" / "classical_baselines"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _extract_classical_features_one(img_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw_32x32_rgb_flat[3072], handcrafted_color_spatial[288])."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        # 1. Raw downsampled 32x32 RGB pixels
        small = rgb.resize((32, 32), Image.Resampling.BILINEAR)
        raw_vec = (np.asarray(small, dtype=np.float32) / 255.0).reshape(-1)

        # 2. Handcrafted color + spatial features on 64x64 image
        med = rgb.resize((64, 64), Image.Resampling.BILINEAR)
        arr_rgb = np.asarray(med, dtype=np.float32) / 255.0
        arr_hsv = np.asarray(med.convert("HSV"), dtype=np.float32) / 255.0

        feats: list[np.ndarray] = []
        # Global 16-bin RGB + 16-bin HSV histograms (6 * 16 = 96 dims)
        for ch in range(3):
            h_rgb, _ = np.histogram(arr_rgb[:, :, ch], bins=16, range=(0.0, 1.0), density=True)
            h_hsv, _ = np.histogram(arr_hsv[:, :, ch], bins=16, range=(0.0, 1.0), density=True)
            feats.append(h_rgb.astype(np.float32))
            feats.append(h_hsv.astype(np.float32))

        # 4x4 spatial grid mean + std in RGB & HSV (16 cells * 12 = 192 dims)
        for gy in range(4):
            y0, y1 = gy * 16, (gy + 1) * 16
            for gx in range(4):
                x0, x1 = gx * 16, (gx + 1) * 16
                cell_rgb = arr_rgb[y0:y1, x0:x1]
                cell_hsv = arr_hsv[y0:y1, x0:x1]
                feats.append(cell_rgb.mean(axis=(0, 1)))
                feats.append(cell_rgb.std(axis=(0, 1)))
                feats.append(cell_hsv.mean(axis=(0, 1)))
                feats.append(cell_hsv.std(axis=(0, 1)))

        hand_vec = np.concatenate(feats, axis=0).astype(np.float32)
        return raw_vec, hand_vec


def extract_all_classical_features(
    rows: list[dict[str, str]],
    workers: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    paths = [DATA_CLEAN / r["rel_path"] for r in rows]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_extract_classical_features_one, paths))
    raw_map = {r["rel_path"]: pair[0] for r, pair in zip(rows, res)}
    hand_map = {r["rel_path"]: pair[1] for r, pair in zip(rows, res)}
    return raw_map, hand_map


@torch.no_grad()
def extract_frozen_convnext_embeddings(
    all_rows: list[dict[str, str]],
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Extract frozen ImageNet-pretrained convnextv2_tiny 768-d features once."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    model = create_seresnext50(
        model_name="convnextv2_tiny.fcmae_ft_in22k_in1k",
        num_classes=0,  # return pooled 768-d embedding before classifier head
        pretrained=True,
        drop_rate=0.0,
        drop_path_rate=0.0,
    ).to(device)
    model.eval()
    mean, std = resolve_model_norm(model)
    tf = build_eval_transforms(img_size=288, crop_mode="squash", mean=mean, std=std)

    # Write a temporary combined CSV in memory via custom dataset wrapping rows
    tmp_csv = OUT_DIR / "_all_clean_tmp.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    ds = GroceryCSVDataset(DATA_CLEAN, tmp_csv, transform=tf, only_originals=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    feats_list: list[np.ndarray] = []
    for images, _ in loader:
        orig_bs = images.size(0)
        images = images.to(device, non_blocking=False)
        if device.type == "cuda" and 0 < orig_bs < batch_size:
            pad_n = batch_size - orig_bs
            images_in = torch.nn.functional.pad(images, (0, 0, 0, 0, 0, 0, 0, pad_n))
        else:
            images_in = images
        out = model(images_in)[:orig_bs]
        feats_list.append(out.float().cpu().numpy())

    tmp_csv.unlink(missing_ok=True)
    embs = np.concatenate(feats_list, axis=0)
    return {r["rel_path"]: embs[i] for i, r in enumerate(all_rows)}


def compute_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    classes_arr: np.ndarray,
    classes_meta: dict[int, dict[str, str]],
) -> dict[str, Any]:
    """Compute Top-1, Top-5, Macro-F1, Macro-Recall, and per-source/coarse metrics."""
    pred_idx = scores.argmax(axis=1)
    y_pred = classes_arr[pred_idx]

    top5_k = min(5, scores.shape[1])
    top5_idx = np.argpartition(scores, -top5_k, axis=1)[:, -top5_k:]
    top5_labels = classes_arr[top5_idx]
    top5_correct = np.any(top5_labels == y_true[:, None], axis=1)

    present = sorted(set(int(x) for x in y_true))
    top1 = float((y_pred == y_true).mean())
    top5 = float(top5_correct.mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0))

    per_class_f1 = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    f1_by_cid = {cid: float(val) for cid, val in zip(present, per_class_f1)}

    by_source: dict[str, dict[str, Any]] = {}
    for src_name in ("klasson", "freiburg"):
        cids = [cid for cid in present if classes_meta[cid]["source"] == src_name]
        cset = set(cids)
        mask = np.array([int(y) in cset for y in y_true], dtype=bool)
        if not mask.any():
            continue
        by_source[src_name] = {
            "n_samples": int(mask.sum()),
            "top1": round(float((y_pred[mask] == y_true[mask]).mean()), 4),
            "top5": round(float(top5_correct[mask].mean()), 4),
            "macro_f1": round(float(np.mean([f1_by_cid[c] for c in cids])), 4),
        }

    by_coarse: dict[str, dict[str, Any]] = {}
    for coarse_name in ("Fruit", "Packages", "Vegetables", "freiburg"):
        cids = [cid for cid in present if classes_meta[cid]["coarse"] == coarse_name]
        cset = set(cids)
        mask = np.array([int(y) in cset for y in y_true], dtype=bool)
        if not mask.any():
            continue
        by_coarse[coarse_name] = {
            "n_samples": int(mask.sum()),
            "top1": round(float((y_pred[mask] == y_true[mask]).mean()), 4),
            "macro_f1": round(float(np.mean([f1_by_cid[c] for c in cids])), 4),
        }

    return {
        "n_samples": int(len(y_true)),
        "top1": round(top1, 4),
        "top5": round(top5, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_recall": round(macro_rec, 4),
        "by_source": by_source,
        "by_coarse": by_coarse,
    }


def _model_scores(clf: Any, X: np.ndarray) -> np.ndarray:
    if hasattr(clf, "predict_log_proba"):
        return clf.predict_log_proba(X)
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return clf.predict_proba(X)


def benchmark_feature_set(
    feat_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    classes_meta: dict[int, dict[str, str]],
    use_pca_for_bayes: bool = False,
) -> dict[str, Any]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    # Optional PCA for high-dim raw pixels (3,072d) so LDA/GNB covariance is well-conditioned
    if use_pca_for_bayes and X_tr_s.shape[1] > 256:
        pca = PCA(n_components=256, random_state=42)
        X_tr_b = pca.fit_transform(X_tr_s)
        X_va_b = pca.transform(X_va_s)
        X_te_b = pca.transform(X_te_s)
        pca_var = round(float(pca.explained_variance_ratio_.sum()), 4)
    else:
        X_tr_b, X_va_b, X_te_b = X_tr_s, X_va_s, X_te_s
        pca_var = 1.0

    results: dict[str, Any] = {
        "feature_dim": int(X_tr.shape[1]),
        "bayes_dim": int(X_tr_b.shape[1]),
        "pca_explained_var": pca_var,
        "models": {},
    }

    # 1. Linear Regression for Classification (RidgeClassifier — L2 least squares on one-hot targets)
    best_ridge = None
    best_ridge_val_f1 = -1.0
    best_alpha = 1.0
    best_fit_s = 0.0
    for alpha in (1.0, 10.0, 100.0, 1000.0, 5000.0):
        t0 = time.perf_counter()
        clf = RidgeClassifier(alpha=alpha, solver="lsqr" if X_tr_s.shape[1] > 1000 else "auto")
        clf.fit(X_tr_s, y_tr)
        fit_s = time.perf_counter() - t0
        val_m = compute_metrics(y_va, _model_scores(clf, X_va_s), clf.classes_, classes_meta)
        if val_m["macro_f1"] > best_ridge_val_f1:
            best_ridge_val_f1 = val_m["macro_f1"]
            best_ridge = clf
            best_alpha = alpha
            best_fit_s = fit_s
            best_ridge_val = val_m

    t0 = time.perf_counter()
    te_scores = _model_scores(best_ridge, X_te_s)
    infer_ms = 1000.0 * (time.perf_counter() - t0) / len(X_te_s)
    te_m = compute_metrics(y_te, te_scores, best_ridge.classes_, classes_meta)
    results["models"]["linear_regression_ridge"] = {
        "best_hyperparam": {"alpha": best_alpha},
        "fit_sec": round(best_fit_s, 3),
        "infer_ms_per_img": round(infer_ms, 4),
        "val": best_ridge_val,
        "test": te_m,
    }
    print(
        f"  [{feat_name:18s}] Linear Regression (Ridge, a={best_alpha:6.0f}) | "
        f"fit={best_fit_s:5.2f}s | Val mF1={best_ridge_val['macro_f1']*100:5.2f}% | "
        f"Test Top-1={te_m['top1']*100:5.2f}%, mF1={te_m['macro_f1']*100:5.2f}%",
        flush=True,
    )

    # 2. Bayesian: Gaussian Naive Bayes (diagonal Gaussian likelihood + Bayes posterior)
    best_nb = None
    best_nb_val_f1 = -1.0
    best_vs = 1e-9
    for vs in (1e-9, 1e-6, 1e-4, 1e-2, 1e-1):
        t0 = time.perf_counter()
        clf = GaussianNB(var_smoothing=vs)
        clf.fit(X_tr_b, y_tr)
        fit_s = time.perf_counter() - t0
        val_m = compute_metrics(y_va, _model_scores(clf, X_va_b), clf.classes_, classes_meta)
        if val_m["macro_f1"] > best_nb_val_f1:
            best_nb_val_f1 = val_m["macro_f1"]
            best_nb = clf
            best_vs = vs
            best_fit_s = fit_s
            best_nb_val = val_m

    t0 = time.perf_counter()
    te_scores = _model_scores(best_nb, X_te_b)
    infer_ms = 1000.0 * (time.perf_counter() - t0) / len(X_te_b)
    te_m = compute_metrics(y_te, te_scores, best_nb.classes_, classes_meta)
    results["models"]["bayesian_gaussian_nb"] = {
        "best_hyperparam": {"var_smoothing": best_vs},
        "fit_sec": round(best_fit_s, 3),
        "infer_ms_per_img": round(infer_ms, 4),
        "val": best_nb_val,
        "test": te_m,
    }
    print(
        f"  [{feat_name:18s}] Bayesian GaussianNB (vs={best_vs:7.0e})   | "
        f"fit={best_fit_s:5.2f}s | Val mF1={best_nb_val['macro_f1']*100:5.2f}% | "
        f"Test Top-1={te_m['top1']*100:5.2f}%, mF1={te_m['macro_f1']*100:5.2f}%",
        flush=True,
    )

    # 3. Bayesian: Shrunk Linear Discriminant Analysis (full shared-covariance Gaussian generative model)
    best_lda = None
    best_lda_val_f1 = -1.0
    best_shrink: Any = "auto"
    for shrink in ("auto", 0.05, 0.1, 0.25, 0.5):
        t0 = time.perf_counter()
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrink)
        clf.fit(X_tr_b, y_tr)
        fit_s = time.perf_counter() - t0
        val_m = compute_metrics(y_va, _model_scores(clf, X_va_b), clf.classes_, classes_meta)
        if val_m["macro_f1"] > best_lda_val_f1:
            best_lda_val_f1 = val_m["macro_f1"]
            best_lda = clf
            best_shrink = shrink
            best_fit_s = fit_s
            best_lda_val = val_m

    t0 = time.perf_counter()
    te_scores = _model_scores(best_lda, X_te_b)
    infer_ms = 1000.0 * (time.perf_counter() - t0) / len(X_te_b)
    te_m = compute_metrics(y_te, te_scores, best_lda.classes_, classes_meta)
    results["models"]["bayesian_shrunk_lda"] = {
        "best_hyperparam": {"shrinkage": best_shrink},
        "fit_sec": round(best_fit_s, 3),
        "infer_ms_per_img": round(infer_ms, 4),
        "val": best_lda_val,
        "test": te_m,
    }
    print(
        f"  [{feat_name:18s}] Bayesian Shrunk LDA (sh={str(best_shrink):4s})     | "
        f"fit={best_fit_s:5.2f}s | Val mF1={best_lda_val['macro_f1']*100:5.2f}% | "
        f"Test Top-1={te_m['top1']*100:5.2f}%, mF1={te_m['macro_f1']*100:5.2f}%",
        flush=True,
    )

    # 4. Random Forest (nonlinear ensemble of decision trees)
    results["models"]["random_forest"] = benchmark_random_forest(
        feat_name=feat_name,
        X_tr=X_tr,
        y_tr=y_tr,
        X_va=X_va,
        y_va=y_va,
        X_te=X_te,
        y_te=y_te,
        classes_meta=classes_meta,
    )

    return results


def benchmark_random_forest(
    feat_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    classes_meta: dict[int, dict[str, str]],
) -> dict[str, Any]:
    """Tune and evaluate RandomForestClassifier (300 trees, sqrt features)."""
    best_rf = None
    best_rf_val_f1 = -1.0
    best_params: dict[str, Any] = {}
    best_fit_s = 0.0
    best_rf_val: dict[str, Any] = {}

    grid = [
        (1, None),
        (2, None),
        (1, "balanced_subsample"),
        (2, "balanced_subsample"),
    ]
    for msl, cw in grid:
        t0 = time.perf_counter()
        clf = RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=msl,
            class_weight=cw,
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        val_m = compute_metrics(y_va, clf.predict_proba(X_va), clf.classes_, classes_meta)
        if val_m["macro_f1"] > best_rf_val_f1:
            best_rf_val_f1 = val_m["macro_f1"]
            best_rf = clf
            best_params = {
                "n_estimators": 300,
                "max_features": "sqrt",
                "min_samples_leaf": msl,
                "class_weight": cw,
            }
            best_fit_s = fit_s
            best_rf_val = val_m

    t0 = time.perf_counter()
    te_scores = best_rf.predict_proba(X_te)
    infer_ms = 1000.0 * (time.perf_counter() - t0) / len(X_te)
    te_m = compute_metrics(y_te, te_scores, best_rf.classes_, classes_meta)
    print(
        f"  [{feat_name:18s}] Random Forest (leaf={best_params['min_samples_leaf']}, cw={str(best_params['class_weight']):18s}) | "
        f"fit={best_fit_s:5.2f}s | Val mF1={best_rf_val['macro_f1']*100:5.2f}% | "
        f"Test Top-1={te_m['top1']*100:5.2f}%, mF1={te_m['macro_f1']*100:5.2f}%",
        flush=True,
    )
    return {
        "best_hyperparam": best_params,
        "fit_sec": round(best_fit_s, 3),
        "infer_ms_per_img": round(infer_ms, 4),
        "val": best_rf_val,
        "test": te_m,
    }


def save_comparison_chart(report: dict[str, Any], save_path: Path) -> None:
    """Create a clean horizontal bar chart comparing classical ML vs SE-ResNeXt50 (IN-1K) on Primary Test."""
    p = report["primary"]

    entries = [
        ("GaussianNB (Raw Pixels)", p["raw_pixels"]["models"]["bayesian_gaussian_nb"]["test"]["top1"] * 100, "#94a3b8"),
        ("Linear Reg / Ridge (Raw Pixels)", p["raw_pixels"]["models"]["linear_regression_ridge"]["test"]["top1"] * 100, "#94a3b8"),
        ("Bayesian LDA (Raw Pixels PCA)", p["raw_pixels"]["models"]["bayesian_shrunk_lda"]["test"]["top1"] * 100, "#94a3b8"),
        ("Random Forest (Raw Pixels)", p["raw_pixels"]["models"]["random_forest"]["test"]["top1"] * 100, "#94a3b8"),
        ("GaussianNB (Color+Grid)", p["color_spatial"]["models"]["bayesian_gaussian_nb"]["test"]["top1"] * 100, "#38bdf8"),
        ("Linear Reg / Ridge (Color+Grid)", p["color_spatial"]["models"]["linear_regression_ridge"]["test"]["top1"] * 100, "#38bdf8"),
        ("Bayesian LDA (Color+Grid)", p["color_spatial"]["models"]["bayesian_shrunk_lda"]["test"]["top1"] * 100, "#38bdf8"),
        ("Random Forest (Color+Grid)", p["color_spatial"]["models"]["random_forest"]["test"]["top1"] * 100, "#38bdf8"),
        ("SE-ResNeXt50 (IN-1K, 40 ep)", 96.87, "#10b981"),
    ]

    labels = [e[0] for e in entries]
    prim_vals = [e[1] for e in entries]
    colors = [e[2] for e in entries]

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.barh(y, prim_vals, height=0.62, color=colors)

    for i, pv in enumerate(prim_vals):
        ax.text(
            pv + 1.0,
            y[i],
            f"{pv:.1f}%",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#065f46" if i == len(entries) - 1 else "#0f172a",
        )

    from matplotlib.patches import Patch
    ax.axhline(7.5, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Primary Test Top-1 Accuracy (%) — n = 989, 104 Classes")
    ax.set_title("GroceryMerged (104 Classes): Classical ML vs. SE-ResNeXt50 (IN-1K)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(
        handles=[
            Patch(facecolor="#10b981", label="SE-ResNeXt50 (IN-1K CNN)"),
            Patch(facecolor="#38bdf8", label="Classical ML — Color+4×4 Grid"),
            Patch(facecolor="#94a3b8", label="Classical ML — Raw Pixels"),
        ],
        loc="lower right",
        fontsize=8.8,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark classical ML baselines on GroceryMerged.")
    parser.add_argument(
        "--only-rf",
        action="store_true",
        help="Run only Random Forest on raw_pixels & color_spatial and merge into existing classical_comparison.json.",
    )
    parser.add_argument(
        "--replot-only",
        action="store_true",
        help="Re-render model_comparison.png from existing classical_comparison.json.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "classical_comparison.json"
    if args.replot_only and json_path.exists():
        with open(json_path, encoding="utf-8") as f:
            report = json.load(f)
        save_comparison_chart(report, OUT_DIR / "model_comparison.png")
        print(f"Re-rendered chart to {OUT_DIR / 'model_comparison.png'}", flush=True)
        return
    classes_meta = load_classes_metadata(DATA_CLEAN / "classes.csv")

    p_train = _read_csv(DATA_CLEAN / "train.csv")
    p_val = _read_csv(DATA_CLEAN / "val.csv")
    p_test = _read_csv(DATA_CLEAN / "test.csv")
    all_rows = p_train + p_val + p_test

    sd_dir = DATA_CLEAN / "splits_store_disjoint"
    sd_train = _read_csv(sd_dir / "merged_train.csv")
    sd_val = _read_csv(sd_dir / "merged_val.csv")
    sd_test = _read_csv(sd_dir / "merged_test.csv")

    print(f"Extracting raw-pixel & handcrafted color+spatial features for {len(all_rows)} images...", flush=True)
    t0 = time.perf_counter()
    raw_map, hand_map = extract_all_classical_features(all_rows, workers=8)
    print(f"  Done in {time.perf_counter()-t0:.1f}s", flush=True)

    def _build_xy(rows: list[dict[str, str]], fmap: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        X = np.stack([fmap[r["rel_path"]] for r in rows], axis=0)
        y = np.array([int(r["label_id"]) for r in rows], dtype=np.int64)
        return X, y

    json_path = OUT_DIR / "classical_comparison.json"
    if args.only_rf and json_path.exists():
        with open(json_path, encoding="utf-8") as f:
            report = json.load(f)
        for split_name, (tr_r, va_r, te_r) in [
            ("primary", (p_train, p_val, p_test)),
            ("store_disjoint", (sd_train, sd_val, sd_test)),
        ]:
            print(f"\n=== RANDOM FOREST: {split_name.upper()} (train={len(tr_r)}, val={len(va_r)}, test={len(te_r)}) ===", flush=True)
            for feat_key, fmap in [
                ("raw_pixels", raw_map),
                ("color_spatial", hand_map),
            ]:
                X_tr, y_tr = _build_xy(tr_r, fmap)
                X_va, y_va = _build_xy(va_r, fmap)
                X_te, y_te = _build_xy(te_r, fmap)
                report[split_name][feat_key]["models"]["random_forest"] = benchmark_random_forest(
                    feat_name=feat_key,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    X_va=X_va,
                    y_va=y_va,
                    X_te=X_te,
                    y_te=y_te,
                    classes_meta=classes_meta,
                )
    else:
        print("Extracting frozen pretrained convnextv2_tiny 768-d embeddings...", flush=True)
        t0 = time.perf_counter()
        emb_map = extract_frozen_convnext_embeddings(all_rows, batch_size=32)
        print(f"  Done in {time.perf_counter()-t0:.1f}s", flush=True)

        report = {}
        for split_name, (tr_r, va_r, te_r) in [
            ("primary", (p_train, p_val, p_test)),
            ("store_disjoint", (sd_train, sd_val, sd_test)),
        ]:
            print(f"\n=== SPLIT: {split_name.upper()} (train={len(tr_r)}, val={len(va_r)}, test={len(te_r)}) ===", flush=True)
            split_res: dict[str, Any] = {}
            for feat_key, fmap, pca_flag in [
                ("raw_pixels", raw_map, True),
                ("color_spatial", hand_map, False),
                ("frozen_convnext_emb", emb_map, False),
            ]:
                X_tr, y_tr = _build_xy(tr_r, fmap)
                X_va, y_va = _build_xy(va_r, fmap)
                X_te, y_te = _build_xy(te_r, fmap)
                split_res[feat_key] = benchmark_feature_set(
                    feat_name=feat_key,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    X_va=X_va,
                    y_va=y_va,
                    X_te=X_te,
                    y_te=y_te,
                    classes_meta=classes_meta,
                    use_pca_for_bayes=pca_flag,
                )
            report[split_name] = split_res

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_comparison_chart(report, OUT_DIR / "model_comparison.png")
    print(f"\nSaved report and chart to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
