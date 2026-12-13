"""Compare 4 input-image resolutions from tiny to high detail (32, 64, 128, 288)
on GroceryMerged Primary Cleaned Test (n = 989, 104 classes) for:
  - SE-ResNeXt50 (IN-1K, best.pt, HFlip TTA)
  - 8 Classical ML models (Random Forest, Bayesian LDA, Linear Reg/Ridge, GaussianNB
    on both Color+4x4 Grid and Raw Pixels features)

Each model is trained normally on clean full-resolution training data; at test time,
every test photo is downsampled to R x R (LANCZOS, simulating tiny -> high detail
input resolution) before entering each model's standard inference pipeline.

Outputs saved to outputs/resolution_benchmark/:
  - resolution_report.json
  - resolution_sample_strip.png
  - resolution_curves.png
  - resolution_heatmap_and_domains.png
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import src  # noqa: F401 - initializes ROCm safety defaults before torch import
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, label_binarize
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.classical_baselines import _read_csv, extract_all_classical_features
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, load_classes_metadata
from src.eval import resolve_amp_dtype
from src.model import DEFAULT_MODEL_NAME, create_seresnext50

ROOT = Path(__file__).resolve().parent.parent
DATA_CLEAN = ROOT / "data_clean"
OUT_DIR = ROOT / "outputs" / "resolution_benchmark"
NUM_CLASSES = 104

RESOLUTIONS = [32, 64, 128, 288]
RES_LABELS = {
    32: "32×32\n(Tiny)",
    64: "64×64\n(Low)",
    128: "128×128\n(Medium)",
    288: "288×288\n(High)",
}
RES_SHORT = {32: "32×32", 64: "64×64", 128: "128×128", 288: "288×288"}

MODEL_SPECS = [
    ("seresnext50_ft", "SE-ResNeXt50 (IN-1K)", "#10b981", "-", 2.8, "o"),
    ("rf_color", "Random Forest (Color+Grid)", "#db2777", "--", 2.1, "s"),
    ("lda_color", "Bayesian LDA (Color+Grid)", "#ea580c", "--", 2.0, "^"),
    ("ridge_color", "Linear Reg / Ridge (Color+Grid)", "#d97706", "--", 1.8, "v"),
    ("gnb_color", "GaussianNB (Color+Grid)", "#dc2626", "--", 1.8, "D"),
    ("rf_raw", "Random Forest (Raw Pixels)", "#7c3aed", ":", 1.8, "s"),
    ("lda_raw", "Bayesian LDA (Raw Pixels PCA)", "#475569", ":", 1.7, "^"),
    ("gnb_raw", "GaussianNB (Raw Pixels)", "#0891b2", ":", 1.6, "D"),
    ("ridge_raw", "Linear Reg / Ridge (Raw Pixels)", "#94a3b8", ":", 1.6, "v"),
]


def degrade_image(rgb: Image.Image, res: int) -> Image.Image:
    """Simulate an input photo captured at R x R resolution.

    For R=288 (High Detail), return the full native image untouched (224-348px)
    so each model sees full available dataset detail. For smaller R, downsample
    with high-quality LANCZOS filtering to R x R.
    """
    if res >= 288:
        return rgb
    return rgb.resize((res, res), Image.Resampling.LANCZOS)


def _extract_classical_at_res_one(args: tuple[Path, int]) -> tuple[np.ndarray, np.ndarray]:
    """Degrade image to res x res, then run the exact classical feature pipeline."""
    img_path, res = args
    with Image.open(img_path) as im:
        rgb = degrade_image(im.convert("RGB"), res)

        # 1. Raw downsampled 32x32 RGB pixels
        small = rgb.resize((32, 32), Image.Resampling.BILINEAR)
        raw_vec = (np.asarray(small, dtype=np.float32) / 255.0).reshape(-1)

        # 2. Handcrafted Color+4x4 Grid features on 64x64 image
        med = rgb.resize((64, 64), Image.Resampling.BILINEAR)
        arr_rgb = np.asarray(med, dtype=np.float32) / 255.0
        arr_hsv = np.asarray(med.convert("HSV"), dtype=np.float32) / 255.0

        feats: list[np.ndarray] = []
        for ch in range(3):
            h_rgb, _ = np.histogram(arr_rgb[:, :, ch], bins=16, range=(0.0, 1.0), density=True)
            h_hsv, _ = np.histogram(arr_hsv[:, :, ch], bins=16, range=(0.0, 1.0), density=True)
            feats.append(h_rgb.astype(np.float32))
            feats.append(h_hsv.astype(np.float32))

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


def extract_test_classical_at_res(
    rows: list[dict[str, str]],
    res: int,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    tasks = [(DATA_CLEAN / r["rel_path"], res) for r in rows]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pairs = list(ex.map(_extract_classical_at_res_one, tasks))
    X_raw = np.stack([p[0] for p in pairs], axis=0)
    X_hand = np.stack([p[1] for p in pairs], axis=0)
    return X_raw, X_hand


class DegradedTestDataset(Dataset):
    """Test dataset that degrades each image to res x res before standard CNN eval transform."""

    def __init__(
        self,
        rows: list[dict[str, str]],
        res: int,
        eval_img_size: int = 288,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        self.rows = rows
        self.res = res
        self.tf = transforms.Compose(
            [
                transforms.Resize(
                    (eval_img_size, eval_img_size),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        r = self.rows[idx]
        with Image.open(DATA_CLEAN / r["rel_path"]) as im:
            rgb = degrade_image(im.convert("RGB"), self.res)
        return self.tf(rgb), int(r["label_id"])


def summarize_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    classes_meta: dict[int, dict[str, str]],
) -> dict[str, Any]:
    labels = list(range(NUM_CLASSES))
    Y_bin = label_binarize(y_true, classes=labels)
    scores_clean = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)

    acc = float(accuracy_score(y_true, y_pred))
    macro_prec = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_roc_auc = float(roc_auc_score(Y_bin, scores_clean, average="macro"))

    by_coarse: dict[str, dict[str, Any]] = {}
    for grp in ("Fruit", "Vegetables", "Packages", "freiburg"):
        cids = [c for c in labels if classes_meta[c]["coarse"] == grp]
        cset = set(cids)
        mask = np.array([int(y) in cset for y in y_true], dtype=bool)
        if not mask.any():
            continue
        by_coarse[grp] = {
            "n_samples": int(mask.sum()),
            "accuracy": round(float((y_pred[mask] == y_true[mask]).mean()), 5),
        }

    return {
        "accuracy": round(acc, 5),
        "macro_precision": round(macro_prec, 5),
        "macro_recall": round(macro_rec, 5),
        "macro_f1": round(macro_f1, 5),
        "macro_roc_auc": round(macro_roc_auc, 5),
        "by_coarse": by_coarse,
    }


@torch.no_grad()
def evaluate_seresnext50_resolutions(
    test_rows: list[dict[str, str]],
    classes_meta: dict[int, dict[str, str]],
) -> dict[str, Any]:
    """Load SE-ResNeXt50 (IN-1K, best.pt) once and evaluate at all 4 resolutions with HFlip TTA."""
    ckpt_path = ROOT / "outputs" / "seresnext50_clean_primary" / "best.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model_name = cfg.get("model", DEFAULT_MODEL_NAME)
    eval_img_size = int(cfg.get("eval_img_size", 288))
    mean = tuple(cfg.get("norm_mean", IMAGENET_MEAN))
    std = tuple(cfg.get("norm_std", IMAGENET_STD))
    amp_dtype = resolve_amp_dtype(cfg.get("amp", "bf16"), device)
    batch_size = 32

    model = create_seresnext50(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        pretrained=False,
        drop_rate=0.0,
        drop_path_rate=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    results_by_res: dict[str, Any] = {}
    for res in RESOLUTIONS:
        t0 = time.perf_counter()
        ds = DegradedTestDataset(test_rows, res=res, eval_img_size=eval_img_size, mean=mean, std=std)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
        all_t: list[np.ndarray] = []
        all_p: list[np.ndarray] = []
        for images, targets in loader:
            orig_bs = int(targets.size(0))
            images = images.to(device, non_blocking=False)
            if device.type == "cuda" and 0 < orig_bs < batch_size:
                images_in = F.pad(images, (0, 0, 0, 0, 0, 0, 0, batch_size - orig_bs))
            else:
                images_in = images
            amp_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with amp_ctx:
                logits = model(images_in)[:orig_bs]
                logits_flip = model(torch.flip(images_in, dims=[-1]))[:orig_bs]
                probs = 0.5 * (F.softmax(logits.float(), dim=1) + F.softmax(logits_flip.float(), dim=1))
            all_t.append(targets.numpy().astype(np.int64))
            all_p.append(probs.cpu().numpy().astype(np.float64))

        y_true = np.concatenate(all_t, axis=0)
        probs_all = np.concatenate(all_p, axis=0)
        y_pred = probs_all.argmax(axis=1)
        m = summarize_predictions(y_true, y_pred, probs_all, classes_meta)
        results_by_res[str(res)] = m
        print(
            f"  [SE-ResNeXt50 IN-1K] {res:3d}px | Acc={m['accuracy']*100:5.2f}% "
            f"Prec={m['macro_precision']*100:5.2f}% Rec={m['macro_recall']*100:5.2f}% "
            f"F1={m['macro_f1']*100:5.2f}% AUC={m['macro_roc_auc']*100:6.3f}% ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
        del model
        torch.cuda.empty_cache()

    return results_by_res


def evaluate_classical_resolutions(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    classes_meta: dict[int, dict[str, str]],
) -> dict[str, dict[str, Any]]:
    """Train all 8 classical models once on clean train data, then test at all 4 resolutions."""
    with open(ROOT / "outputs" / "classical_baselines" / "classical_comparison.json", encoding="utf-8") as f:
        classical_json = json.load(f)

    print(f"Extracting clean training features for {len(train_rows)} images...", flush=True)
    t0 = time.perf_counter()
    raw_map, hand_map = extract_all_classical_features(train_rows, workers=8)
    X_tr_raw = np.stack([raw_map[r["rel_path"]] for r in train_rows], axis=0)
    X_tr_hand = np.stack([hand_map[r["rel_path"]] for r in train_rows], axis=0)
    y_tr = np.array([int(r["label_id"]) for r in train_rows], dtype=np.int64)
    y_te = np.array([int(r["label_id"]) for r in test_rows], dtype=np.int64)
    print(f"  Train feature extraction done in {time.perf_counter()-t0:.1f}s", flush=True)

    # Fit preprocessors + 8 models once on clean train set using tuned best hyperparams
    scaler_raw = StandardScaler().fit(X_tr_raw)
    X_tr_raw_s = scaler_raw.transform(X_tr_raw)
    pca_raw = PCA(n_components=256, random_state=42).fit(X_tr_raw_s)
    X_tr_raw_b = pca_raw.transform(X_tr_raw_s)

    scaler_hand = StandardScaler().fit(X_tr_hand)
    X_tr_hand_s = scaler_hand.transform(X_tr_hand)

    cfg_raw = classical_json["primary"]["raw_pixels"]["models"]
    cfg_hand = classical_json["primary"]["color_spatial"]["models"]

    print("Fitting all 8 classical models on clean training set...", flush=True)
    ridge_raw = RidgeClassifier(alpha=float(cfg_raw["linear_regression_ridge"]["best_hyperparam"]["alpha"]), solver="lsqr").fit(X_tr_raw_s, y_tr)
    gnb_raw = GaussianNB(var_smoothing=float(cfg_raw["bayesian_gaussian_nb"]["best_hyperparam"]["var_smoothing"])).fit(X_tr_raw_b, y_tr)
    lda_raw = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=cfg_raw["bayesian_shrunk_lda"]["best_hyperparam"]["shrinkage"]).fit(X_tr_raw_b, y_tr)
    hp_rf_raw = cfg_raw["random_forest"]["best_hyperparam"]
    rf_raw = RandomForestClassifier(
        n_estimators=int(hp_rf_raw.get("n_estimators", 300)),
        max_features=hp_rf_raw.get("max_features", "sqrt"),
        min_samples_leaf=int(hp_rf_raw.get("min_samples_leaf", 1)),
        class_weight=hp_rf_raw.get("class_weight", None),
        random_state=42,
        n_jobs=-1,
    ).fit(X_tr_raw, y_tr)

    ridge_color = RidgeClassifier(alpha=float(cfg_hand["linear_regression_ridge"]["best_hyperparam"]["alpha"]), solver="auto").fit(X_tr_hand_s, y_tr)
    gnb_color = GaussianNB(var_smoothing=float(cfg_hand["bayesian_gaussian_nb"]["best_hyperparam"]["var_smoothing"])).fit(X_tr_hand_s, y_tr)
    lda_color = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=cfg_hand["bayesian_shrunk_lda"]["best_hyperparam"]["shrinkage"]).fit(X_tr_hand_s, y_tr)
    hp_rf_col = cfg_hand["random_forest"]["best_hyperparam"]
    rf_color = RandomForestClassifier(
        n_estimators=int(hp_rf_col.get("n_estimators", 300)),
        max_features=hp_rf_col.get("max_features", "sqrt"),
        min_samples_leaf=int(hp_rf_col.get("min_samples_leaf", 1)),
        class_weight=hp_rf_col.get("class_weight", None),
        random_state=42,
        n_jobs=-1,
    ).fit(X_tr_hand, y_tr)

    out: dict[str, dict[str, Any]] = {
        k: {}
        for k in (
            "ridge_raw", "gnb_raw", "lda_raw", "rf_raw",
            "ridge_color", "gnb_color", "lda_color", "rf_color",
        )
    }

    for res in RESOLUTIONS:
        X_te_raw, X_te_hand = extract_test_classical_at_res(test_rows, res=res, workers=8)
        X_te_raw_s = scaler_raw.transform(X_te_raw)
        X_te_raw_b = pca_raw.transform(X_te_raw_s)
        X_te_hand_s = scaler_hand.transform(X_te_hand)

        eval_jobs = [
            ("ridge_raw", ridge_raw, X_te_raw_s, "decision"),
            ("gnb_raw", gnb_raw, X_te_raw_b, "log_proba"),
            ("lda_raw", lda_raw, X_te_raw_b, "log_proba"),
            ("rf_raw", rf_raw, X_te_raw, "proba"),
            ("ridge_color", ridge_color, X_te_hand_s, "decision"),
            ("gnb_color", gnb_color, X_te_hand_s, "log_proba"),
            ("lda_color", lda_color, X_te_hand_s, "log_proba"),
            ("rf_color", rf_color, X_te_hand, "proba"),
        ]
        print(f"  --- Classical eval at {res}×{res} ---", flush=True)
        for key, clf, X_in, mode in eval_jobs:
            if mode == "decision":
                scores = clf.decision_function(X_in).astype(np.float64)
            elif mode == "log_proba":
                scores = clf.predict_log_proba(X_in).astype(np.float64)
            else:
                scores = clf.predict_proba(X_in).astype(np.float64)
            y_pred = clf.classes_[scores.argmax(axis=1)]
            m = summarize_predictions(y_te, y_pred, scores, classes_meta)
            out[key][str(res)] = m
            print(
                f"    {key:14s} | Acc={m['accuracy']*100:5.2f}% F1={m['macro_f1']*100:5.2f}% AUC={m['macro_roc_auc']*100:6.3f}%",
                flush=True,
            )

    return out


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_sample_strip(test_rows: list[dict[str, str]], save_path: Path) -> None:
    """Visual strip showing 4 representative grocery products across the 4 resolutions."""
    wanted = [
        ("Fruit", "Golden-Delicious"),
        ("Vegetables", "Carrots"),
        ("Packages", "Arla-Medium-Fat-Milk"),
        ("freiburg", "tea"),
    ]
    picked: list[tuple[str, str, Path]] = []
    for coarse_lbl, target_lbl in wanted:
        match = next((r for r in test_rows if r["label"] == target_lbl), None)
        if match is None:
            match = next(r for r in test_rows if r["coarse"] == coarse_lbl)
        picked.append((coarse_lbl if coarse_lbl != "freiburg" else "Freiburg", match["label"], DATA_CLEAN / match["rel_path"]))

    fig, axes = plt.subplots(len(picked), len(RESOLUTIONS), figsize=(11.2, 10.6))
    for r_idx, (domain, lbl, img_p) in enumerate(picked):
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            orig_w, orig_h = rgb.size
            for c_idx, res in enumerate(RESOLUTIONS):
                ax = axes[r_idx, c_idx]
                deg = degrade_image(rgb, res)
                # Render degraded image scaled up to 288x288 (bilinear for CNN view, crisp pixel feel for tiny)
                vis = deg.resize((288, 288), Image.Resampling.BILINEAR)
                ax.imshow(vis)
                ax.set_xticks([])
                ax.set_yticks([])
                if r_idx == 0:
                    ax.set_title(RES_LABELS[res], fontsize=10.5, fontweight="bold", pad=8)
                if c_idx == 0:
                    ax.set_ylabel(f"{domain}\n{lbl}\n({orig_w}×{orig_h})", fontsize=9.2, fontweight="bold")

    fig.suptitle(
        "Visual Input Detail Across the 4 Evaluated Resolutions (Tiny 32×32 → High Detail 288×288)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_resolution_curves(report: dict[str, Any], save_path: Path) -> None:
    """3-panel line plot: Accuracy, Macro F1, and Macro ROC-AUC vs. Input Resolution."""
    x = np.arange(len(RESOLUTIONS))
    x_labels = [RES_LABELS[r] for r in RESOLUTIONS]
    metrics_panels = [
        ("accuracy", "Top-1 Accuracy (%)", (10, 105)),
        ("macro_f1", "Macro F1 Score (%)", (10, 105)),
        ("macro_roc_auc", "Macro OvR ROC-AUC (%)", (78, 101.5)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
    for ax, (m_key, m_title, ylim) in zip(axes, metrics_panels):
        for key, label, color, ls, lw, marker in MODEL_SPECS:
            vals = [report["models"][key][str(r)][m_key] * 100.0 for r in RESOLUTIONS]
            ax.plot(x, vals, label=label, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=6.0)
            # Annotate SE-ResNeXt50 (IN-1K) and top classical Random Forest (Color+Grid) without collisions
            if key == "seresnext50_ft":
                for xi, v in zip(x, vals):
                    fmt = "{:.2f}%" if (m_key == "macro_roc_auc" and v >= 99.0) else "{:.1f}%"
                    if xi == 0 and m_key == "macro_f1":
                        # At 32px Macro-F1, RF (65.2%) > SE-ResNeXt50 (63.9%), so place CNN label below
                        ax.text(xi, v - 2.6, fmt.format(v), ha="center", va="top", fontsize=8.4, fontweight="bold", color="#065f46")
                    else:
                        offset_y = 2.0 if m_key != "macro_roc_auc" else 0.45
                        ax.text(xi, v + offset_y, fmt.format(v), ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065f46")
            elif key == "rf_color":
                for xi, v in zip(x, vals):
                    if xi == 0 and m_key == "accuracy":
                        ax.text(xi, v - 2.6, f"{v:.1f}%", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#9d174d")
                    elif xi == 0 and m_key == "macro_roc_auc":
                        ax.text(xi, v - 0.55, f"{v:.1f}%", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#9d174d")
                    else:
                        offset_y = 2.0 if m_key != "macro_roc_auc" else 0.40
                        ax.text(xi, v + offset_y, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#9d174d")

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.2)
        ax.set_ylim(*ylim)
        ax.set_title(m_title, fontsize=11.5, fontweight="bold", pad=10)
        ax.grid(alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Primary Test Score (%)", fontsize=10.5, fontweight="bold")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=True,
        fontsize=9.2,
    )
    fig.suptitle(
        "Effect of Input Image Resolution (32×32 → 288×288) — SE-ResNeXt50 (IN-1K) vs. Classical ML (n = 989)",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 0.94])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_and_domains(report: dict[str, Any], save_path: Path) -> None:
    """2-panel chart: (Left) 9-model x 4-resolution Accuracy heatmap + Gain; (Right) SE-ResNeXt50 domain sensitivity."""
    fig, (ax_hm, ax_dom) = plt.subplots(
        1, 2, figsize=(17.2, 6.6), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.28}
    )

    # Left Panel: Annotated Heatmap (rows = models, cols = 32, 64, 128, 288, plus Δ gain column)
    mat = np.zeros((len(MODEL_SPECS), len(RESOLUTIONS)), dtype=np.float64)
    labels = []
    for i, (key, disp, *_) in enumerate(MODEL_SPECS):
        labels.append(disp)
        for j, r in enumerate(RESOLUTIONS):
            mat[i, j] = report["models"][key][str(r)]["accuracy"] * 100.0

    im = ax_hm.imshow(mat, cmap="YlGnBu", vmin=10.0, vmax=100.0, aspect="auto")
    ax_hm.set_xticks(range(len(RESOLUTIONS)))
    ax_hm.set_xticklabels([RES_LABELS[r] for r in RESOLUTIONS], fontsize=9.2, fontweight="bold")
    ax_hm.set_yticks(range(len(labels)))
    ax_hm.set_yticklabels(labels, fontsize=9.2)
    ax_hm.set_title(
        "Top-1 Accuracy (%) Across Input Resolutions\n(Primary Test, n = 989, 104 Classes)",
        fontsize=11.2,
        fontweight="bold",
        pad=10,
    )

    for i in range(len(MODEL_SPECS)):
        for j in range(len(RESOLUTIONS)):
            v = mat[i, j]
            txt_c = "white" if v >= 62.0 else "#0f172a"
            ax_hm.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9.0, fontweight="bold", color=txt_c)
        # Right-edge Δ annotation showing gain from 32px -> 288px
        delta = mat[i, -1] - mat[i, 0]
        d_color = "#065f46" if delta >= 5.0 else ("#475569" if abs(delta) < 1.0 else "#1d4ed8")
        ax_hm.text(
            len(RESOLUTIONS) - 0.35,
            i,
            f"  Δ {delta:+.1f} pp",
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=d_color,
        )

    ax_hm.set_xlim(-0.5, len(RESOLUTIONS) + 0.55)
    ax_hm.axhline(0.5, color="#0f172a", linewidth=1.2, linestyle="--", alpha=0.8)
    ax_hm.axhline(4.5, color="#64748b", linewidth=0.9, linestyle=":", alpha=0.8)
    ax_hm.spines["right"].set_visible(False)
    ax_hm.spines["top"].set_visible(False)

    # Right Panel: SE-ResNeXt50 (IN-1K) Domain Breakdown across 4 resolutions
    domains = [
        ("Fruit", "Fruit (28 cls, n=237)", "#f59e0b", "o", 2.4, 99.5),
        ("Vegetables", "Vegetables (22 cls, n=131)", "#16a34a", "s", 2.4, 104.2),
        ("Packages", "Packages (31 cls, n=175)", "#2563eb", "^", 2.4, 94.8),
        ("freiburg", "Freiburg (23 cls, n=446)", "#ef4444", "D", -5.0, 89.8),
    ]
    x = np.arange(len(RESOLUTIONS))
    ser_res = report["models"]["seresnext50_ft"]
    for d_key, d_lbl, d_col, d_mk, y0_off, y_end_pos in domains:
        vals = [ser_res[str(r)]["by_coarse"][d_key]["accuracy"] * 100.0 for r in RESOLUTIONS]
        ax_dom.plot(x, vals, label=d_lbl, color=d_col, linewidth=2.5, marker=d_mk, markersize=7.0)
        ax_dom.text(x[0], vals[0] + y0_off, f"{vals[0]:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=d_col)
        ax_dom.annotate(
            f"{vals[-1]:.1f}%",
            xy=(x[-1], vals[-1]),
            xytext=(x[-1] + 0.14, y_end_pos),
            ha="left",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color=d_col,
            arrowprops=dict(arrowstyle="-", color=d_col, lw=0.8, alpha=0.65),
        )

    ax_dom.set_xticks(x)
    ax_dom.set_xticklabels([RES_LABELS[r] for r in RESOLUTIONS], fontsize=9.2, fontweight="bold")
    ax_dom.set_xlim(-0.28, len(RESOLUTIONS) - 0.30)
    ax_dom.set_ylim(0, 110)
    ax_dom.set_ylabel("SE-ResNeXt50 (IN-1K) Top-1 Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax_dom.set_title(
        "SE-ResNeXt50 (IN-1K): Resolution Sensitivity by Category\n(Which grocery categories need high detail most?)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )
    ax_dom.grid(alpha=0.28)
    ax_dom.legend(loc="lower right", fontsize=8.8, framealpha=0.95)
    ax_dom.spines["top"].set_visible(False)
    ax_dom.spines["right"].set_visible(False)

    fig.suptitle(
        "Resolution Benchmark Deep Dive — Model Scaling (Tiny 32×32 → High 288×288) & Category Breakdown",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.13, top=0.84, wspace=0.34)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="4-resolution input sweep for SE-ResNeXt50 (IN-1K) + Classical ML.")
    parser.add_argument("--replot-only", action="store_true", help="Re-render charts from cached resolution_report.json.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    classes_meta = load_classes_metadata(DATA_CLEAN / "classes.csv")
    train_rows = _read_csv(DATA_CLEAN / "train.csv")
    test_rows = _read_csv(DATA_CLEAN / "test.csv")
    report_path = OUT_DIR / "resolution_report.json"

    if args.replot_only and report_path.exists():
        print("Loading cached resolution_report.json...", flush=True)
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
    else:
        t_start = time.perf_counter()
        print("=== Running 4-Resolution Benchmark (32, 64, 128, 288) on Primary Test (n=989) ===", flush=True)
        models_out: dict[str, Any] = {}
        models_out["seresnext50_ft"] = evaluate_seresnext50_resolutions(test_rows, classes_meta)
        classical_out = evaluate_classical_resolutions(train_rows, test_rows, classes_meta)
        models_out.update(classical_out)

        report = {
            "split": "primary_test",
            "n_samples": len(test_rows),
            "num_classes": NUM_CLASSES,
            "resolutions": RESOLUTIONS,
            "models": models_out,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Benchmark completed in {time.perf_counter()-t_start:.1f}s", flush=True)

    plot_sample_strip(test_rows, OUT_DIR / "resolution_sample_strip.png")
    plot_resolution_curves(report, OUT_DIR / "resolution_curves.png")
    plot_heatmap_and_domains(report, OUT_DIR / "resolution_heatmap_and_domains.png")
    print(f"Saved all 3 resolution charts to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
