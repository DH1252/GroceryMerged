"""Compute full classification metrics (Confusion Matrix, Accuracy, Precision,
Recall, F1, Macro & Micro OvR ROC-AUC) across Deep CNNs and Classical ML
models on GroceryMerged, and generate publication-ready charts.

Charts saved to outputs/metrics_charts/:
  1. metrics_comparison.png             - 5-metric comparison (Acc, Prec, Rec, F1, ROC-AUC)
  2. roc_auc_curves.png                 - Multi-class Macro OvR ROC curves + zoomed insets
  3. confusion_matrix_full_and_coarse.png - Full 104x104 + 4x4 Coarse CMs (ConvNeXt-V2 Tiny)
  4. confusion_matrix_errors_zoom.png   - Annotated focused CMs of misclassified classes
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import src  # noqa: F401 - initializes ROCm safety defaults before torch import
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, label_binarize
from torch.utils.data import DataLoader

from src.classical_baselines import _read_csv, extract_all_classical_features
from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    GroceryCSVDataset,
    build_eval_transforms,
    load_classes_metadata,
)
from src.eval import resolve_amp_dtype
from src.model import DEFAULT_MODEL_NAME, create_seresnext50

ROOT = Path(__file__).resolve().parent.parent
DATA_CLEAN = ROOT / "data_clean"
OUT_DIR = ROOT / "outputs" / "metrics_charts"
CACHE_DIR = OUT_DIR / "_cache"
NUM_CLASSES = 104
COARSE_ORDER = ["Fruit", "Vegetables", "Packages", "freiburg"]
COARSE_DISPLAY = {
    "Fruit": "Fruit\n(28 cls)",
    "Vegetables": "Vegetables\n(22 cls)",
    "Packages": "Packages\n(31 cls)",
    "freiburg": "Freiburg\n(23 cls)",
}
COARSE_SHORT = {
    "Fruit": "Fruit",
    "Vegetables": "Vegetables",
    "Packages": "Packages",
    "freiburg": "Freiburg",
}


# ---------------------------------------------------------------------------
# 1. Inference helpers (full N x 104 probability / score matrices)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_cnn_probs(
    ckpt_path: Path,
    csv_path: Path,
    tta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a trained checkpoint on csv_path and return (y_true, probs[N, C])."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model_name = cfg.get("model", DEFAULT_MODEL_NAME)
    num_classes = int(cfg.get("num_classes", NUM_CLASSES))
    eval_img_size = int(cfg.get("eval_img_size", 288))
    eval_crop_mode = cfg.get("eval_crop_mode", "squash")
    mean = tuple(cfg.get("norm_mean", IMAGENET_MEAN))
    std = tuple(cfg.get("norm_std", IMAGENET_STD))

    # RX 9070 safety: ConvNeXt-V2 always fp32 (bs=16); SE-ResNeXt50 uses cfg amp (bf16, bs=32)
    is_convnext = "convnext" in model_name.lower()
    amp_mode = "none" if is_convnext else cfg.get("amp", "bf16")
    batch_size = 16 if is_convnext else 32
    amp_dtype = resolve_amp_dtype(amp_mode, device)

    tf = build_eval_transforms(
        img_size=eval_img_size,
        crop_mode=eval_crop_mode,
        mean=mean,
        std=std,
    )
    ds = GroceryCSVDataset(DATA_CLEAN, csv_path, transform=tf, only_originals=True)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    model = create_seresnext50(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
        drop_rate=0.0,
        drop_path_rate=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, targets in loader:
        orig_bs = int(targets.size(0))
        images = images.to(device, non_blocking=False)
        if device.type == "cuda" and 0 < orig_bs < batch_size:
            pad_n = batch_size - orig_bs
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
                probs = 0.5 * (
                    F.softmax(logits.float(), dim=1)
                    + F.softmax(logits_flip.float(), dim=1)
                )
            else:
                probs = F.softmax(logits.float(), dim=1)

        all_targets.append(targets.numpy().astype(np.int64))
        all_probs.append(probs.cpu().numpy().astype(np.float64))

    if device.type == "cuda":
        torch.cuda.synchronize()
        del model
        torch.cuda.empty_cache()

    return np.concatenate(all_targets, axis=0), np.concatenate(all_probs, axis=0)


def fit_and_predict_classical(
    classical_json: dict[str, Any],
    split_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    feat_key: str,
    use_pca_for_bayes: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Refit each classical model with its best val hyperparam and return
    {model_key: (y_pred, scores[N, 104])} for exact metrics & ROC-AUC."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    if use_pca_for_bayes and X_tr_s.shape[1] > 256:
        pca = PCA(n_components=256, random_state=42)
        X_tr_b = pca.fit_transform(X_tr_s)
        X_te_b = pca.transform(X_te_s)
    else:
        X_tr_b, X_te_b = X_tr_s, X_te_s

    models_cfg = classical_json[split_name][feat_key]["models"]
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # 1. Linear Regression (RidgeClassifier) -> OvR decision scores
    alpha = float(models_cfg["linear_regression_ridge"]["best_hyperparam"]["alpha"])
    ridge = RidgeClassifier(alpha=alpha, solver="lsqr" if X_tr_s.shape[1] > 1000 else "auto")
    ridge.fit(X_tr_s, y_tr)
    ridge_scores = ridge.decision_function(X_te_s).astype(np.float64)
    ridge_pred = ridge.classes_[ridge_scores.argmax(axis=1)]
    out["linear_regression_ridge"] = (ridge_pred, ridge_scores)

    # 2. Bayesian Gaussian Naive Bayes -> log-probabilities (avoids float64 exp underflow ties)
    vs = float(models_cfg["bayesian_gaussian_nb"]["best_hyperparam"]["var_smoothing"])
    gnb = GaussianNB(var_smoothing=vs)
    gnb.fit(X_tr_b, y_tr)
    gnb_scores = gnb.predict_log_proba(X_te_b).astype(np.float64)
    gnb_pred = gnb.classes_[gnb_scores.argmax(axis=1)]
    out["bayesian_gaussian_nb"] = (gnb_pred, gnb_scores)

    # 3. Bayesian Shrunk LDA -> log-probabilities (avoids float64 exp underflow ties)
    shrink = models_cfg["bayesian_shrunk_lda"]["best_hyperparam"]["shrinkage"]
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrink)
    lda.fit(X_tr_b, y_tr)
    lda_scores = lda.predict_log_proba(X_te_b).astype(np.float64)
    lda_pred = lda.classes_[lda_scores.argmax(axis=1)]
    out["bayesian_shrunk_lda"] = (lda_pred, lda_scores)

    # 4. Random Forest (nonlinear decision-tree ensemble) -> exact calibrated vote probabilities
    if "random_forest" in models_cfg:
        out["random_forest"] = fit_and_predict_rf(
            models_cfg["random_forest"]["best_hyperparam"], X_tr, y_tr, X_te
        )

    return out


def fit_and_predict_rf(
    best_hp: dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit RandomForestClassifier with tuned hyperparameters and return (y_pred, probs[N, C])."""
    rf = RandomForestClassifier(
        n_estimators=int(best_hp.get("n_estimators", 300)),
        max_features=best_hp.get("max_features", "sqrt"),
        min_samples_leaf=int(best_hp.get("min_samples_leaf", 1)),
        class_weight=best_hp.get("class_weight", None),
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    rf_probs = rf.predict_proba(X_te).astype(np.float64)
    rf_pred = rf.classes_[rf_probs.argmax(axis=1)]
    return rf_pred, rf_probs


# ---------------------------------------------------------------------------
# 2. Exact full metric & ROC curve calculation
# ---------------------------------------------------------------------------

def compute_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1 (macro & weighted), and OvR ROC-AUC (macro & micro)."""
    labels = list(range(NUM_CLASSES))
    Y_bin = label_binarize(y_true, classes=labels)

    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_prec = float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    weighted_rec = float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))

    # Replace any -inf/+inf safely (e.g., extreme log-prob) while preserving exact ranking
    scores_clean = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)
    macro_roc_auc = float(roc_auc_score(Y_bin, scores_clean, average="macro"))
    micro_roc_auc = float(roc_auc_score(Y_bin, scores_clean, average="micro"))

    # Macro-average ROC curve on a dense grid (extra dense in [0, 0.05] for inset)
    fpr_grid = np.unique(
        np.concatenate([
            np.linspace(0.0, 0.02, 400),
            np.linspace(0.02, 0.10, 200),
            np.linspace(0.10, 1.0, 300),
        ])
    )
    mean_tpr = np.zeros_like(fpr_grid)
    for c in range(NUM_CLASSES):
        fpr_c, tpr_c, _ = roc_curve(Y_bin[:, c], scores_clean[:, c])
        mean_tpr += np.interp(fpr_grid, fpr_c, tpr_c)
    mean_tpr /= NUM_CLASSES
    # Ensure curve starts cleanly at (0, 0)
    fpr_curve = np.concatenate([[0.0], fpr_grid])
    tpr_curve = np.concatenate([[0.0], mean_tpr])

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(acc, 5),
        "macro_precision": round(macro_prec, 5),
        "macro_recall": round(macro_rec, 5),
        "macro_f1": round(macro_f1, 5),
        "weighted_precision": round(weighted_prec, 5),
        "weighted_recall": round(weighted_rec, 5),
        "weighted_f1": round(weighted_f1, 5),
        "macro_roc_auc": round(macro_roc_auc, 5),
        "micro_roc_auc": round(micro_roc_auc, 5),
        "roc_fpr": fpr_curve.tolist(),
        "roc_tpr": tpr_curve.tolist(),
    }


# ---------------------------------------------------------------------------
# 3. Chart Generators
# ---------------------------------------------------------------------------

MODEL_ORDER = [
    ("gnb_raw", "GaussianNB (Raw Pixels)", "#94a3b8"),
    ("ridge_raw", "Linear Reg / Ridge (Raw Pixels)", "#94a3b8"),
    ("lda_raw", "Bayesian LDA (Raw Pixels PCA)", "#94a3b8"),
    ("rf_raw", "Random Forest (Raw Pixels)", "#94a3b8"),
    ("gnb_color", "GaussianNB (Color+Grid)", "#38bdf8"),
    ("ridge_color", "Linear Reg / Ridge (Color+Grid)", "#38bdf8"),
    ("lda_color", "Bayesian LDA (Color+Grid)", "#38bdf8"),
    ("rf_color", "Random Forest (Color+Grid)", "#38bdf8"),
    ("seresnext50_ft", "SE-ResNeXt50 (IN-1K, 40 ep)", "#10b981"),
]


def plot_metrics_comparison(report: dict[str, Any], save_path: Path) -> None:
    """5-column horizontal bar chart: Accuracy, Precision, Recall, F1, ROC-AUC (Primary Split only)."""
    metrics_spec = [
        ("accuracy", "Accuracy (%)"),
        ("macro_precision", "Macro Precision (%)"),
        ("macro_recall", "Macro Recall (%)"),
        ("macro_f1", "Macro F1 (%)"),
        ("macro_roc_auc", "Macro ROC-AUC (%)"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(21.5, 6.2), sharey=True)
    y = np.arange(len(MODEL_ORDER))
    h = 0.62
    labels = [disp for _, disp, _ in MODEL_ORDER]
    colors = [col for _, _, col in MODEL_ORDER]

    for col_idx, (m_key, m_title) in enumerate(metrics_spec):
        ax = axes[col_idx]
        prim_vals = [report["primary"][k][m_key] * 100.0 for k, _, _ in MODEL_ORDER]
        ax.barh(y, prim_vals, h, color=colors)

        for i, pv in enumerate(prim_vals):
            fmt = "{:.2f}%" if (m_key == "macro_roc_auc" and pv >= 99.0) else "{:.1f}%"
            ax.text(
                pv + 1.2,
                y[i],
                fmt.format(pv),
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color="#065f46" if i == len(MODEL_ORDER) - 1 else "#0f172a",
            )

        # Separator line between Classical models (0..7) and Deep CNN (8)
        ax.axhline(7.5, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_title(m_title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.8)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#10b981", label="SE-ResNeXt50 (IN-1K CNN)"),
        Patch(facecolor="#38bdf8", label="Classical ML — Color+4×4 Grid"),
        Patch(facecolor="#94a3b8", label="Classical ML — Raw Pixels"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.955),
        ncol=3,
        frameon=True,
        fontsize=9.8,
    )
    fig.suptitle(
        "GroceryMerged Primary Test (n = 989, 104 Classes) — Accuracy, Precision, Recall, F1 & ROC-AUC",
        fontsize=13.8,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.55,
        0.008,
        "SE-ResNeXt50 (IN-1K, best.pt) evaluated with horizontal-flip TTA; Precision, Recall, F1, and OvR ROC-AUC are macro-averaged over 104 classes.",
        ha="center",
        fontsize=8.8,
        color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.90])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_auc_curves(report: dict[str, Any], save_path: Path) -> None:
    """Single-panel Multi-Class Macro-Average OvR ROC curves (Primary Test, SE-ResNeXt50 IN-1K vs Classical ML)."""
    curve_styles = [
        ("seresnext50_ft", "SE-ResNeXt50 (IN-1K)", "#10b981", "-", 2.6),
        ("rf_color", "Random Forest (Color+Grid)", "#db2777", "--", 2.0),
        ("lda_color", "Bayesian LDA (Color+Grid)", "#ea580c", "--", 1.9),
        ("gnb_color", "GaussianNB (Color+Grid)", "#dc2626", "--", 1.8),
        ("ridge_color", "Linear Reg / Ridge (Color+Grid)", "#d97706", "--", 1.8),
        ("lda_raw", "Bayesian LDA (Raw Pixels PCA)", "#475569", ":", 1.7),
        ("rf_raw", "Random Forest (Raw Pixels)", "#7c3aed", ":", 1.7),
        ("gnb_raw", "GaussianNB (Raw Pixels)", "#0891b2", ":", 1.6),
        ("ridge_raw", "Linear Reg / Ridge (Raw Pixels)", "#94a3b8", ":", 1.6),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 7.6))
    split_data = report["primary"]
    for m_key, m_label, color, ls, lw in curve_styles:
        if m_key not in split_data:
            continue
        d = split_data[m_key]
        macro_auc = d["macro_roc_auc"]
        micro_auc = d["micro_roc_auc"]
        lbl = f"{m_label}  (Macro {macro_auc:.4f} | Micro {micro_auc:.4f})"
        ax.plot(d["roc_fpr"], d["roc_tpr"], color=color, linestyle=ls, linewidth=lw, label=lbl)

    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle="--", linewidth=1.1, label="Random Chance (0.5000)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (Macro-Averaged OvR)", fontsize=10.5)
    ax.set_ylabel("True Positive Rate (Macro-Averaged OvR)", fontsize=10.5)
    ax.set_title(
        "Multi-Class One-vs-Rest ROC-AUC Curves — Primary Cleaned Test (n = 989, 104 Classes)\n"
        "SE-ResNeXt50 (IN-1K) vs. Classical ML (Random Forest, Bayesian, Linear Regression)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.96)

    # Zoomed-in top-left inset placed cleanly above the legend
    axins = inset_axes(
        ax,
        width="100%",
        height="100%",
        bbox_to_anchor=(0.54, 0.45, 0.42, 0.30),
        bbox_transform=ax.transAxes,
        loc="lower left",
        borderpad=0.0,
    )
    for m_key, _, color, ls, lw in curve_styles[:3]:
        if m_key not in split_data:
            continue
        d = split_data[m_key]
        axins.plot(d["roc_fpr"], d["roc_tpr"], color=color, linestyle=ls, linewidth=lw)
    axins.set_xlim(0.0, 0.05)
    axins.set_ylim(0.85, 1.005)
    axins.set_xticks([0.0, 0.025, 0.05])
    axins.set_yticks([0.85, 0.90, 0.95, 1.00])
    axins.tick_params(labelsize=8.0)
    axins.set_title("Zoom: FPR 0–5%, TPR 85–100%", fontsize=8.5, fontweight="bold", pad=4)
    axins.grid(alpha=0.3)
    ax.add_patch(
        plt.Rectangle((0.0, 0.85), 0.05, 0.15, fill=False, edgecolor="#64748b", linewidth=1.0, linestyle=":")
    )

    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.09, top=0.90)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_full_and_coarse(
    cm_primary: np.ndarray,
    classes_meta: dict[int, dict[str, str]],
    report: dict[str, Any],
    save_path: Path,
) -> None:
    """1x2 chart: Full 104x104 grouped CM (left) + 4x4 Coarse CM (right) for SE-ResNeXt50 (IN-1K) Primary."""
    ordered_ids: list[int] = []
    group_bounds: list[tuple[str, int, int]] = []
    for grp in COARSE_ORDER:
        grp_ids = sorted(
            [cid for cid in range(NUM_CLASSES) if classes_meta[cid]["coarse"] == grp],
            key=lambda c: classes_meta[c]["label"].lower(),
        )
        start = len(ordered_ids)
        ordered_ids.extend(grp_ids)
        group_bounds.append((grp, start, len(ordered_ids)))

    order_arr = np.array(ordered_ids, dtype=np.int64)
    cid_to_coarse_idx = {
        cid: COARSE_ORDER.index(classes_meta[cid]["coarse"])
        for cid in range(NUM_CLASSES)
    }

    cm_coarse = np.zeros((4, 4), dtype=np.int64)
    for i in range(NUM_CLASSES):
        ci = cid_to_coarse_idx[i]
        for j in range(NUM_CLASSES):
            if cm_primary[i, j]:
                cm_coarse[ci, cid_to_coarse_idx[j]] += cm_primary[i, j]

    m_dict = report["primary"]["seresnext50_ft"]
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(17.4, 6.9), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.48}
    )

    # Left: Full 104x104 row-normalized confusion matrix
    cm_ord = cm_primary[np.ix_(order_arr, order_arr)].astype(np.float64)
    row_sums = cm_ord.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_ord, row_sums, out=np.zeros_like(cm_ord), where=row_sums > 0)

    im = ax_left.imshow(
        cm_norm,
        cmap="Blues",
        norm=mcolors.PowerNorm(gamma=0.45, vmin=0.0, vmax=1.0),
        interpolation="nearest",
        aspect="equal",
    )
    err_y, err_x = np.where((cm_ord > 0) & (~np.eye(NUM_CLASSES, dtype=bool)))
    if len(err_y) > 0:
        ax_left.scatter(
            err_x,
            err_y,
            s=16,
            c="#ef4444",
            alpha=0.88,
            edgecolors="none",
            label=f"Misclassifications ({int(cm_ord[err_y, err_x].sum())} errs)",
        )

    tick_pos = []
    tick_lbl = []
    for grp, s_idx, e_idx in group_bounds:
        if s_idx > 0:
            ax_left.axhline(s_idx - 0.5, color="#475569", linewidth=1.1, linestyle="--", alpha=0.8)
            ax_left.axvline(s_idx - 0.5, color="#475569", linewidth=1.1, linestyle="--", alpha=0.8)
        tick_pos.append((s_idx + e_idx - 1) / 2.0)
        tick_lbl.append(COARSE_DISPLAY[grp])

    ax_left.set_xticks(tick_pos)
    ax_left.set_xticklabels(tick_lbl, fontsize=9.0, fontweight="bold")
    ax_left.set_yticks(tick_pos)
    ax_left.set_yticklabels(tick_lbl, fontsize=9.0, fontweight="bold")
    ax_left.set_xlabel("Predicted Class (grouped into 4 coarse domains)", fontsize=9.8)
    ax_left.set_ylabel("True Class (104 fine-grained classes)", fontsize=9.8)
    ax_left.set_title(
        f"104×104 Confusion Matrix — Primary Cleaned Test (n = 989)\n"
        f"Acc {m_dict['accuracy']*100:.2f}% | Macro-F1 {m_dict['macro_f1']*100:.2f}% | "
        f"Macro ROC-AUC {m_dict['macro_roc_auc']*100:.2f}%",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    ax_left.legend(loc="lower left", fontsize=8.8, framealpha=0.92)
    cbar = fig.colorbar(im, ax=ax_left, fraction=0.044, pad=0.03)
    cbar.set_label("Row-Normalized Recall", fontsize=8.8)

    # Right: 4x4 Coarse-Domain confusion matrix
    c_row_sums = cm_coarse.sum(axis=1, keepdims=True)
    cm_coarse_pct = np.divide(
        cm_coarse.astype(np.float64),
        c_row_sums,
        out=np.zeros_like(cm_coarse, dtype=np.float64),
        where=c_row_sums > 0,
    ) * 100.0

    ax_right.imshow(cm_coarse_pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="equal")
    coarse_labels = [COARSE_SHORT[g] for g in COARSE_ORDER]
    ax_right.set_xticks(range(4))
    ax_right.set_xticklabels(coarse_labels, fontsize=10.0, fontweight="bold")
    ax_right.set_yticks(range(4))
    ax_right.set_yticklabels(coarse_labels, fontsize=10.0, fontweight="bold")
    ax_right.set_xlabel("Predicted Coarse Domain", fontsize=9.8)
    ax_right.set_ylabel("True Coarse Domain", fontsize=9.8)
    coarse_acc = float(np.trace(cm_coarse)) / float(cm_coarse.sum()) * 100.0
    cross_errs = int(cm_coarse.sum() - np.trace(cm_coarse))
    ax_right.set_title(
        f"4×4 Coarse-Domain Confusion Matrix — Primary Test (n = 989)\n"
        f"(Coarse-Domain Accuracy: {coarse_acc:.2f}% | {cross_errs} cross-domain errors)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    for i in range(4):
        for j in range(4):
            cnt = int(cm_coarse[i, j])
            pct = cm_coarse_pct[i, j]
            txt_color = "white" if pct >= 55.0 else ("#0f172a" if cnt > 0 else "#94a3b8")
            ax_right.text(
                j,
                i,
                f"{cnt:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold" if i == j else "normal",
                color=txt_color,
            )

    fig.suptitle(
        "SE-ResNeXt50 (IN-1K) — Full 104-Class & Coarse-Domain Confusion Matrices (Primary Test)",
        fontsize=13.8,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_errors_zoom(
    cm_primary: np.ndarray,
    classes_meta: dict[int, dict[str, str]],
    save_path: Path,
) -> None:
    """Single readable annotated confusion matrix restricted to all confused classes (Primary Test, SE-ResNeXt50 IN-1K)."""
    total_errs = int(cm_primary.sum() - np.trace(cm_primary))
    off = cm_primary.copy()
    np.fill_diagonal(off, 0)
    err_score = off.sum(axis=1) + off.sum(axis=0)
    cids = sorted(
        [cid for cid in range(NUM_CLASSES) if err_score[cid] > 0],
        key=lambda c: (COARSE_ORDER.index(classes_meta[c]["coarse"]), classes_meta[c]["label"].lower()),
    )
    sub = cm_primary[np.ix_(cids, cids)]
    sub_errs = int(sub.sum() - np.trace(sub))

    sub_norm = np.zeros_like(sub, dtype=np.float64)
    for i, cid in enumerate(cids):
        tot_row = cm_primary[cid].sum()
        if tot_row > 0:
            sub_norm[i] = sub[i] / float(tot_row)

    n = len(cids)
    rgb = np.ones((n, n, 3), dtype=np.float64)
    blues = plt.get_cmap("Blues")
    reds = plt.get_cmap("OrRd")
    max_off = max(1, int(np.max(sub * (~np.eye(n, dtype=bool)))))

    for i in range(n):
        for j in range(n):
            if i == j:
                val = 0.20 + 0.72 * sub_norm[i, j]
                rgb[i, j] = blues(val)[:3]
            elif sub[i, j] > 0:
                val = 0.28 + 0.68 * (np.log1p(sub[i, j]) / np.log1p(max_off))
                rgb[i, j] = reds(val)[:3]
            else:
                rgb[i, j] = (0.975, 0.98, 0.99)

    fig, ax = plt.subplots(figsize=(11.8, 10.6))
    ax.imshow(rgb, aspect="equal")
    short_labels = [classes_meta[c]["label"] for c in cids]
    ax.set_xticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8.8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(short_labels, fontsize=8.8)
    ax.set_xlabel("Predicted Class", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("True Class", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"SE-ResNeXt50 (IN-1K) — Annotated Error Confusion Matrix (Primary Test, n = 989)\n"
        f"All {n} of 104 Confused Classes | Covers {sub_errs}/{total_errs} errors "
        f"(other {104 - n} classes = 100% perfect)",
        fontsize=11.8,
        fontweight="bold",
        pad=12,
    )

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#e2e8f0", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(n):
        for j in range(n):
            cnt = int(sub[i, j])
            if cnt == 0:
                continue
            if i == j:
                color = "white" if sub_norm[i, j] >= 0.55 else "#0f172a"
                ax.text(j, i, f"{cnt}", ha="center", va="center", fontsize=8.6, fontweight="bold", color=color)
            else:
                is_dark = (np.log1p(cnt) / np.log1p(max_off)) > 0.65
                ax.text(
                    j,
                    i,
                    f"{cnt}",
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    fontweight="bold",
                    color="white" if is_dark else "#7f1d1d",
                )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _load_or_build_seresnext50_cm(cache_path: Path) -> np.ndarray:
    """Load SE-ResNeXt50 (IN-1K) primary TTA confusion matrix from predictions CSV or cache."""
    preds_csv = ROOT / "outputs" / "seresnext50_clean_primary" / "test_tta_predictions.csv"
    if preds_csv.exists():
        rows = _read_csv(preds_csv)
        yt = np.array([int(r["true_label_id"]) for r in rows], dtype=np.int64)
        yp = np.array([int(r["pred_label_id"]) for r in rows], dtype=np.int64)
        cm = confusion_matrix(yt, yp, labels=list(range(NUM_CLASSES)))
        np.save(cache_path, cm)
        return cm
    return np.load(cache_path)


# ---------------------------------------------------------------------------
# 4. Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Primary Split metrics & generate charts (SE-ResNeXt50 IN-1K vs Classical ML).")
    parser.add_argument("--replot-only", action="store_true", help="Reuse cached metrics/CM and only re-render charts.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    classes_meta = load_classes_metadata(DATA_CLEAN / "classes.csv")

    report_path = OUT_DIR / "full_metrics_report.json"
    cm_primary_path = CACHE_DIR / "cm_seresnext50_primary.npy"

    if args.replot_only and report_path.exists():
        print("Loading cached primary report and SE-ResNeXt50 (IN-1K) confusion matrix...", flush=True)
        with open(report_path, encoding="utf-8") as f:
            full_report = json.load(f)
        # Keep only Primary split with SE-ResNeXt50 (IN-1K) + Classical ML
        keep_keys = [k for k, _, _ in MODEL_ORDER]
        report = {"primary": {k: full_report["primary"][k] for k in keep_keys}}
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        cm_primary = _load_or_build_seresnext50_cm(cm_primary_path)
    else:
        t_start = time.perf_counter()
        report = {"primary": {}}
        p_csv = DATA_CLEAN / "test.csv"

        # 1. Deep CNN: SE-ResNeXt50 (IN-1K, best.pt) on Primary Split
        t0 = time.perf_counter()
        y_true, probs = predict_cnn_probs(
            ROOT / "outputs" / "seresnext50_clean_primary" / "best.pt",
            p_csv,
            tta=True,
        )
        y_pred = probs.argmax(axis=1)
        m = compute_full_metrics(y_true, y_pred, probs)
        report["primary"]["seresnext50_ft"] = m
        cm_primary = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
        np.save(cm_primary_path, cm_primary)
        print(
            f"  [primary] seresnext50_ft       | Acc={m['accuracy']*100:5.2f}% "
            f"Prec={m['macro_precision']*100:5.2f}% Rec={m['macro_recall']*100:5.2f}% "
            f"F1={m['macro_f1']*100:5.2f}% ROC-AUC={m['macro_roc_auc']*100:6.3f}% "
            f"({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        # 2. Pure Classical ML models (Raw Pixels & Color+Grid) on Primary Split
        with open(ROOT / "outputs" / "classical_baselines" / "classical_comparison.json", encoding="utf-8") as f:
            classical_json = json.load(f)

        p_train = _read_csv(DATA_CLEAN / "train.csv")
        p_val = _read_csv(DATA_CLEAN / "val.csv")
        p_test = _read_csv(p_csv)
        all_rows = p_train + p_val + p_test

        print(f"Extracting classical features for {len(all_rows)} images...", flush=True)
        t0 = time.perf_counter()
        raw_map, hand_map = extract_all_classical_features(all_rows, workers=8)
        print(f"  Feature extraction done in {time.perf_counter()-t0:.1f}s", flush=True)

        def _xy(rows: list[dict[str, str]], fmap: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            X = np.stack([fmap[r["rel_path"]] for r in rows], axis=0)
            y = np.array([int(r["label_id"]) for r in rows], dtype=np.int64)
            return X, y

        key_map = {
            ("raw_pixels", "linear_regression_ridge"): "ridge_raw",
            ("raw_pixels", "bayesian_gaussian_nb"): "gnb_raw",
            ("raw_pixels", "bayesian_shrunk_lda"): "lda_raw",
            ("raw_pixels", "random_forest"): "rf_raw",
            ("color_spatial", "linear_regression_ridge"): "ridge_color",
            ("color_spatial", "bayesian_gaussian_nb"): "gnb_color",
            ("color_spatial", "bayesian_shrunk_lda"): "lda_color",
            ("color_spatial", "random_forest"): "rf_color",
        }

        for feat_key, fmap, use_pca in [
            ("raw_pixels", raw_map, True),
            ("color_spatial", hand_map, False),
        ]:
            X_tr, y_tr = _xy(p_train, fmap)
            X_te, y_te = _xy(p_test, fmap)
            preds_dict = fit_and_predict_classical(
                classical_json=classical_json,
                split_name="primary",
                X_tr=X_tr,
                y_tr=y_tr,
                X_te=X_te,
                feat_key=feat_key,
                use_pca_for_bayes=use_pca,
            )
            for m_name, (y_pred, scores) in preds_dict.items():
                short_k = key_map[(feat_key, m_name)]
                m = compute_full_metrics(y_te, y_pred, scores)
                report["primary"][short_k] = m
                print(
                    f"  [primary] {short_k:20s} | Acc={m['accuracy']*100:5.2f}% "
                    f"Prec={m['macro_precision']*100:5.2f}% Rec={m['macro_recall']*100:5.2f}% "
                    f"F1={m['macro_f1']*100:5.2f}% ROC-AUC={m['macro_roc_auc']*100:6.3f}%",
                    flush=True,
                )

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"All metrics computed in {time.perf_counter()-t_start:.1f}s", flush=True)

    # 3. Generate all 4 charts
    plot_metrics_comparison(report, OUT_DIR / "metrics_comparison.png")
    plot_roc_auc_curves(report, OUT_DIR / "roc_auc_curves.png")
    plot_confusion_full_and_coarse(
        cm_primary, classes_meta, report, OUT_DIR / "confusion_matrix_full_and_coarse.png"
    )
    plot_confusion_errors_zoom(
        cm_primary, classes_meta, OUT_DIR / "confusion_matrix_errors_zoom.png"
    )
    print(f"Saved all 4 charts to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
