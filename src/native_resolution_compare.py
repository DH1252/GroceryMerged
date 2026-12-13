"""Compare Natively-Trained Models Across 4 Resolutions (32, 64, 128, 288)
vs. Test-Time Degradation on GroceryMerged Primary Test (n = 989, 104 classes).

Models evaluated:
  - SE-ResNeXt50 (IN-1K) trained & evaluated natively at 32, 64, 128, and 256->288
  - 8 Classical ML models (Random Forest, Bayesian LDA, Linear Reg/Ridge, GaussianNB
    on both Native Color+4x4 Grid and Train+Test Matched Raw Pixels)

Also benchmarks native CPU (bs=1) and GPU (bs=32) inference latency across resolutions.

Outputs saved to outputs/native_resolution_comparison/:
  - native_resolution_report.json
  - native_vs_testtime_curves.png
  - native_resolution_heatmap.png
  - native_training_curves_4res.png
"""

from __future__ import annotations

import argparse
import csv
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
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.classical_baselines import _read_csv
from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    GroceryCSVDataset,
    build_eval_transforms,
    load_classes_metadata,
)
from src.eval import resolve_amp_dtype
from src.model import DEFAULT_MODEL_NAME, create_seresnext50
from src.resolution_benchmark import (
    MODEL_SPECS,
    NUM_CLASSES,
    RES_LABELS,
    RESOLUTIONS,
    degrade_image,
    summarize_predictions,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_CLEAN = ROOT / "data_clean"
OUT_DIR = ROOT / "outputs" / "native_resolution_comparison"
TESTTIME_REPORT_PATH = ROOT / "outputs" / "resolution_benchmark" / "resolution_report.json"

CNN_NATIVE_RUNS = {
    32: ROOT / "outputs" / "seresnext50_native_32",
    64: ROOT / "outputs" / "seresnext50_native_64",
    128: ROOT / "outputs" / "seresnext50_native_128",
    288: ROOT / "outputs" / "seresnext50_clean_primary",
}


# ---------------------------------------------------------------------------
# 1. Native SE-ResNeXt50 evaluation + CPU/GPU latency benchmark
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_native_cnn_at_res(
    res: int,
    run_dir: Path,
    test_csv: Path,
    classes_meta: dict[int, dict[str, str]],
) -> dict[str, Any]:
    ckpt_path = run_dir / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model_name = cfg.get("model", DEFAULT_MODEL_NAME)
    eval_img_size = int(cfg.get("eval_img_size", res))
    eval_crop_mode = cfg.get("eval_crop_mode", "squash")
    mean = tuple(cfg.get("norm_mean", IMAGENET_MEAN))
    std = tuple(cfg.get("norm_std", IMAGENET_STD))

    model = create_seresnext50(
        model_name=model_name,
        num_classes=NUM_CLASSES,
        pretrained=False,
        drop_rate=0.0,
        drop_path_rate=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 1. Measure real CPU single-image latency (bs=1, no TTA)
    dummy_cpu = torch.randn(1, 3, eval_img_size, eval_img_size)
    for _ in range(5):
        _ = model(dummy_cpu)
    n_runs = 25 if eval_img_size >= 256 else 40
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = model(dummy_cpu)
    cpu_ms_per_img = 1000.0 * (time.perf_counter() - t0) / n_runs

    # 2. Evaluate on Primary Test with HFlip TTA on GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    amp_dtype = resolve_amp_dtype(cfg.get("amp", "bf16"), device)
    model.to(device)

    tf = build_eval_transforms(
        img_size=eval_img_size,
        crop_mode=eval_crop_mode,
        mean=mean,
        std=std,
    )
    ds = GroceryCSVDataset(DATA_CLEAN, test_csv, transform=tf, only_originals=True)
    batch_size = 32
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    all_t: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    gpu_eval_s = 0.0
    n_batches = 0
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
        t_b = time.perf_counter()
        with amp_ctx:
            logits = model(images_in)[:orig_bs]
            logits_flip = model(torch.flip(images_in, dims=[-1]))[:orig_bs]
            probs = 0.5 * (F.softmax(logits.float(), dim=1) + F.softmax(logits_flip.float(), dim=1))
        if device.type == "cuda":
            torch.cuda.synchronize()
        # Exclude first batch warmup from steady-state GPU latency
        if n_batches >= 1 and orig_bs == batch_size:
            gpu_eval_s += time.perf_counter() - t_b
        n_batches += 1
        all_t.append(targets.numpy().astype(np.int64))
        all_p.append(probs.cpu().numpy().astype(np.float64))

    steady_imgs = max(1, (n_batches - 2) * batch_size)
    gpu_tta_ms_per_img = 1000.0 * gpu_eval_s / steady_imgs

    y_true = np.concatenate(all_t, axis=0)
    probs_all = np.concatenate(all_p, axis=0)
    y_pred = probs_all.argmax(axis=1)
    m = summarize_predictions(y_true, y_pred, probs_all, classes_meta)
    m["train_img_size"] = int(cfg.get("img_size", res))
    m["eval_img_size"] = eval_img_size
    m["best_epoch"] = int(ckpt.get("epoch", -1))
    m["best_source"] = str(ckpt.get("best_source", "unknown"))
    m["cpu_ms_per_img"] = round(cpu_ms_per_img, 2)
    m["gpu_tta_ms_per_img"] = round(gpu_tta_ms_per_img, 3)

    # Read total train time from history.csv
    hist_csv = run_dir / "history.csv"
    if hist_csv.exists():
        with open(hist_csv, newline="", encoding="utf-8") as f:
            hrows = list(csv.DictReader(f))
        m["train_total_min"] = round(sum(float(r["epoch_sec"]) for r in hrows) / 60.0, 1)

    if device.type == "cuda":
        torch.cuda.synchronize()
        del model
        torch.cuda.empty_cache()

    print(
        f"  [Native CNN {res:3d}px] Acc={m['accuracy']*100:5.2f}% Prec={m['macro_precision']*100:5.2f}% "
        f"Rec={m['macro_recall']*100:5.2f}% F1={m['macro_f1']*100:5.2f}% AUC={m['macro_roc_auc']*100:6.3f}% | "
        f"CPU={cpu_ms_per_img:5.1f}ms/img | GPU(TTA)={gpu_tta_ms_per_img:4.2f}ms/img",
        flush=True,
    )
    return m


# ---------------------------------------------------------------------------
# 2. Native Classical ML training & eval at each resolution
# ---------------------------------------------------------------------------

def _extract_native_classical_one(args: tuple[Path, int]) -> tuple[np.ndarray, np.ndarray]:
    """Extract matched-resolution raw pixels (32x32 from R x R) & native R x R Color+4x4 Grid."""
    img_path, res = args
    with Image.open(img_path) as im:
        rgb = degrade_image(im.convert("RGB"), res)

        # 1. Matched-resolution Raw Pixels (32x32 RGB = 3,072d)
        small = rgb.resize((32, 32), Image.Resampling.BILINEAR)
        raw_vec = (np.asarray(small, dtype=np.float32) / 255.0).reshape(-1)

        # 2. Native R x R Color + 4x4 Spatial Grid (exact R x R pixels, no upsampling/downsampling mismatch)
        # Ensure divisible by 4 (32, 64, 128, 288 are all multiples of 4)
        grid_img = rgb if rgb.size == (res, res) else rgb.resize((res, res), Image.Resampling.BILINEAR)
        arr_rgb = np.asarray(grid_img, dtype=np.float32) / 255.0
        arr_hsv = np.asarray(grid_img.convert("HSV"), dtype=np.float32) / 255.0

        feats: list[np.ndarray] = []
        for ch in range(3):
            h_rgb, _ = np.histogram(arr_rgb[:, :, ch], bins=16, range=(0.0, 1.0), density=True)
            h_hsv, _ = np.histogram(arr_hsv[:, :, ch], bins=16, range=(0.0, 1.0), density=True)
            feats.append(h_rgb.astype(np.float32))
            feats.append(h_hsv.astype(np.float32))

        step = res // 4
        for gy in range(4):
            y0, y1 = gy * step, (gy + 1) * step
            for gx in range(4):
                x0, x1 = gx * step, (gx + 1) * step
                cell_rgb = arr_rgb[y0:y1, x0:x1]
                cell_hsv = arr_hsv[y0:y1, x0:x1]
                feats.append(cell_rgb.mean(axis=(0, 1)))
                feats.append(cell_rgb.std(axis=(0, 1)))
                feats.append(cell_hsv.mean(axis=(0, 1)))
                feats.append(cell_hsv.std(axis=(0, 1)))

        hand_vec = np.concatenate(feats, axis=0).astype(np.float32)
        return raw_vec, hand_vec


def extract_native_classical_batch(
    rows: list[dict[str, str]],
    res: int,
    workers: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    tasks = [(DATA_CLEAN / r["rel_path"], res) for r in rows]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pairs = list(ex.map(_extract_native_classical_one, tasks))
    return (
        np.stack([p[0] for p in pairs], axis=0),
        np.stack([p[1] for p in pairs], axis=0),
    )


def eval_native_classical_all(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    classes_meta: dict[int, dict[str, str]],
) -> dict[str, dict[str, Any]]:
    with open(ROOT / "outputs" / "classical_baselines" / "classical_comparison.json", encoding="utf-8") as f:
        classical_json = json.load(f)
    cfg_raw = classical_json["primary"]["raw_pixels"]["models"]
    cfg_hand = classical_json["primary"]["color_spatial"]["models"]

    y_tr = np.array([int(r["label_id"]) for r in train_rows], dtype=np.int64)
    y_te = np.array([int(r["label_id"]) for r in test_rows], dtype=np.int64)

    out: dict[str, dict[str, Any]] = {
        k: {}
        for k in (
            "ridge_raw", "gnb_raw", "lda_raw", "rf_raw",
            "ridge_color", "gnb_color", "lda_color", "rf_color",
        )
    }

    for res in RESOLUTIONS:
        t0 = time.perf_counter()
        print(f"  [Native Classical {res:3d}px] Extracting native {res}x{res} train+test features...", flush=True)
        X_tr_raw, X_tr_hand = extract_native_classical_batch(train_rows, res=res, workers=8)
        X_te_raw, X_te_hand = extract_native_classical_batch(test_rows, res=res, workers=8)
        feat_ms = 1000.0 * (time.perf_counter() - t0) / (len(train_rows) + len(test_rows))

        scaler_raw = StandardScaler().fit(X_tr_raw)
        X_tr_raw_s = scaler_raw.transform(X_tr_raw)
        X_te_raw_s = scaler_raw.transform(X_te_raw)
        pca_raw = PCA(n_components=256, random_state=42).fit(X_tr_raw_s)
        X_tr_raw_b = pca_raw.transform(X_tr_raw_s)
        X_te_raw_b = pca_raw.transform(X_te_raw_s)

        scaler_hand = StandardScaler().fit(X_tr_hand)
        X_tr_hand_s = scaler_hand.transform(X_tr_hand)
        X_te_hand_s = scaler_hand.transform(X_te_hand)

        hp_rf_raw = cfg_raw["random_forest"]["best_hyperparam"]
        hp_rf_col = cfg_hand["random_forest"]["best_hyperparam"]

        jobs = [
            ("ridge_raw", RidgeClassifier(alpha=float(cfg_raw["linear_regression_ridge"]["best_hyperparam"]["alpha"]), solver="lsqr"), X_tr_raw_s, X_te_raw_s, "decision"),
            ("gnb_raw", GaussianNB(var_smoothing=float(cfg_raw["bayesian_gaussian_nb"]["best_hyperparam"]["var_smoothing"])), X_tr_raw_b, X_te_raw_b, "log_proba"),
            ("lda_raw", LinearDiscriminantAnalysis(solver="lsqr", shrinkage=cfg_raw["bayesian_shrunk_lda"]["best_hyperparam"]["shrinkage"]), X_tr_raw_b, X_te_raw_b, "log_proba"),
            ("rf_raw", RandomForestClassifier(n_estimators=int(hp_rf_raw.get("n_estimators", 300)), max_features=hp_rf_raw.get("max_features", "sqrt"), min_samples_leaf=int(hp_rf_raw.get("min_samples_leaf", 1)), class_weight=hp_rf_raw.get("class_weight", None), random_state=42, n_jobs=-1), X_tr_raw, X_te_raw, "proba"),
            ("ridge_color", RidgeClassifier(alpha=float(cfg_hand["linear_regression_ridge"]["best_hyperparam"]["alpha"]), solver="auto"), X_tr_hand_s, X_te_hand_s, "decision"),
            ("gnb_color", GaussianNB(var_smoothing=float(cfg_hand["bayesian_gaussian_nb"]["best_hyperparam"]["var_smoothing"])), X_tr_hand_s, X_te_hand_s, "log_proba"),
            ("lda_color", LinearDiscriminantAnalysis(solver="lsqr", shrinkage=cfg_hand["bayesian_shrunk_lda"]["best_hyperparam"]["shrinkage"]), X_tr_hand_s, X_te_hand_s, "log_proba"),
            ("rf_color", RandomForestClassifier(n_estimators=int(hp_rf_col.get("n_estimators", 300)), max_features=hp_rf_col.get("max_features", "sqrt"), min_samples_leaf=int(hp_rf_col.get("min_samples_leaf", 1)), class_weight=hp_rf_col.get("class_weight", None), random_state=42, n_jobs=-1), X_tr_hand, X_te_hand, "proba"),
        ]

        for key, clf, X_tr_in, X_te_in, mode in jobs:
            t_fit = time.perf_counter()
            clf.fit(X_tr_in, y_tr)
            fit_s = time.perf_counter() - t_fit

            t_inf = time.perf_counter()
            if mode == "decision":
                scores = clf.decision_function(X_te_in).astype(np.float64)
            elif mode == "log_proba":
                scores = clf.predict_log_proba(X_te_in).astype(np.float64)
            else:
                scores = clf.predict_proba(X_te_in).astype(np.float64)
            infer_ms = 1000.0 * (time.perf_counter() - t_inf) / len(X_te_in) + feat_ms

            y_pred = clf.classes_[scores.argmax(axis=1)]
            m = summarize_predictions(y_te, y_pred, scores, classes_meta)
            m["fit_sec"] = round(fit_s, 2)
            m["cpu_ms_per_img"] = round(infer_ms, 2)
            out[key][str(res)] = m
            print(
                f"    {key:14s} | Acc={m['accuracy']*100:5.2f}% F1={m['macro_f1']*100:5.2f}% "
                f"AUC={m['macro_roc_auc']*100:6.3f}% | fit={fit_s:5.2f}s",
                flush=True,
            )

    return out


# ---------------------------------------------------------------------------
# 3. Charts
# ---------------------------------------------------------------------------

def plot_native_vs_testtime_curves(
    native_report: dict[str, Any],
    testtime_report: dict[str, Any],
    save_path: Path,
) -> None:
    """3-panel comparison: Native vs Test-Time Acc, Macro-F1, and CPU Latency Pareto Frontier."""
    x = np.arange(len(RESOLUTIONS))
    x_labels = [RES_LABELS[r] for r in RESOLUTIONS]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.4))

    # Panels 0 & 1: Accuracy and Macro F1 comparing Native Training vs Test-Time Degradation
    for ax, m_key, m_title in [
        (axes[0], "accuracy", "Top-1 Accuracy (%): Native Training vs. Test-Time"),
        (axes[1], "macro_f1", "Macro F1 (%): Native Training vs. Test-Time"),
    ]:
        # 1. SE-ResNeXt50 Native (solid dark emerald)
        nat_cnn = [native_report["models"]["seresnext50_ft"][str(r)][m_key] * 100.0 for r in RESOLUTIONS]
        tt_cnn = [testtime_report["models"]["seresnext50_ft"][str(r)][m_key] * 100.0 for r in RESOLUTIONS]
        ax.plot(x, nat_cnn, color="#059669", linestyle="-", linewidth=2.8, marker="o", markersize=7.5, label="SE-ResNeXt50 — Trained Natively at R×R")
        ax.plot(x, tt_cnn, color="#14b8a6", linestyle="--", linewidth=2.3, marker="o", markersize=6.0, alpha=0.85, label="SE-ResNeXt50 — Trained at 256px (Test-Time Degraded)")

        # Shade gap between native and test-time
        ax.fill_between(x, tt_cnn, nat_cnn, color="#10b981", alpha=0.10)

        # Value annotations for CNN Native vs Test-Time
        for xi, (nv, tv) in enumerate(zip(nat_cnn, tt_cnn)):
            if xi == 0:
                ax.text(xi, nv + 2.2, f"{nv:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")
                ax.text(xi, tv - 2.6, f"{tv:.1f}%", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#0f766e")
            elif xi == 1:
                # Near crossover at 64px: place higher above, lower below
                if nv >= tv:
                    ax.text(xi, nv + 2.0, f"{nv:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065f46")
                    ax.text(xi, tv - 2.6, f"{tv:.1f}%", ha="center", va="top", fontsize=7.9, color="#0f766e")
                else:
                    ax.text(xi, tv + 2.0, f"{tv:.1f}%", ha="center", va="bottom", fontsize=7.9, color="#0f766e")
                    ax.text(xi, nv - 2.8, f"{nv:.1f}%", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#065f46")
            else:
                ax.text(xi, nv + 2.0, f"{nv:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065f46")

        # 2. Key Classical models trained natively
        classical_plot = [
            ("rf_color", "Random Forest (Native Color+Grid)", "#db2777", "-", 2.1, "s"),
            ("lda_color", "Bayesian LDA (Native Color+Grid)", "#ea580c", "--", 1.8, "^"),
            ("ridge_color", "Linear Reg / Ridge (Native Color+Grid)", "#d97706", "--", 1.6, "v"),
            ("rf_raw", "Random Forest (Matched Raw Pixels)", "#7c3aed", ":", 1.7, "s"),
            ("lda_raw", "Bayesian LDA (Matched Raw Pixels)", "#475569", ":", 1.5, "^"),
        ]
        for key, lbl, col, ls, lw, mk in classical_plot:
            vals = [native_report["models"][key][str(r)][m_key] * 100.0 for r in RESOLUTIONS]
            ax.plot(x, vals, color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=5.5, label=lbl)
            if key == "rf_color":
                for xi, v in enumerate(vals):
                    if xi == 0 and m_key == "accuracy":
                        ax.text(xi, v - 2.6, f"{v:.1f}%", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#9d174d")
                    else:
                        ax.text(xi, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#9d174d")

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.2)
        ax.set_ylim(15, 106)
        ax.set_title(m_title, fontsize=11.0, fontweight="bold", pad=10)
        ax.grid(alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Primary Test Score (%)", fontsize=10.2, fontweight="bold")

    # Panel 2: Accuracy vs CPU Single-Image Latency Pareto Frontier
    ax_p = axes[2]
    cnn_lat = [native_report["models"]["seresnext50_ft"][str(r)]["cpu_ms_per_img"] for r in RESOLUTIONS]
    cnn_acc = [native_report["models"]["seresnext50_ft"][str(r)]["accuracy"] * 100.0 for r in RESOLUTIONS]
    ax_p.plot(cnn_lat, cnn_acc, color="#059669", linewidth=2.8, marker="o", markersize=8.5, label="SE-ResNeXt50 (Native R×R)")

    offsets = [(6, -12), (8, -6), (8, -10), (-14, -18)]
    for r, lat, acc, (dx, dy) in zip(RESOLUTIONS, cnn_lat, cnn_acc, offsets):
        ax_p.annotate(
            f"{r}×{r}\n{acc:.1f}% ({lat:.1f}ms)",
            xy=(lat, acc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#065f46",
        )

    # Plot native classical models at 128px (best speed/acc point) for context
    for key, lbl, col, mk in [
        ("rf_color", "RF Color+Grid (128px)", "#db2777", "s"),
        ("lda_color", "LDA Color+Grid (128px)", "#ea580c", "^"),
    ]:
        lat = native_report["models"][key]["128"]["cpu_ms_per_img"]
        acc = native_report["models"][key]["128"]["accuracy"] * 100.0
        ax_p.scatter([lat], [acc], color=col, marker=mk, s=75, zorder=5)
        ax_p.annotate(
            f"{lbl}\n{acc:.1f}% ({lat:.1f}ms)",
            xy=(lat, acc),
            xytext=(8, -4),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color=col,
        )

    ax_p.set_xscale("log")
    ax_p.set_xlim(max(0.5, min(cnn_lat) * 0.3), max(cnn_lat) * 2.2)
    ax_p.set_ylim(45, 104)
    ax_p.set_xlabel("CPU Single-Image Latency (ms/img, log scale)", fontsize=9.8, fontweight="bold")
    ax_p.set_ylabel("Top-1 Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax_p.set_title("Accuracy vs. CPU Speed Pareto Frontier\n(Native Resolution Trade-Off)", fontsize=11.0, fontweight="bold", pad=10)
    ax_p.grid(which="both", alpha=0.25)
    ax_p.spines["top"].set_visible(False)
    ax_p.spines["right"].set_visible(False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        bbox_to_anchor=(0.36, -0.02),
        ncol=2,
        frameon=True,
        fontsize=8.8,
    )
    fig.suptitle(
        "Native Multi-Resolution Training (32 → 64 → 128 → 288px) vs. Test-Time Degradation (n = 989)",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.14, 1.0, 0.94])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_native_heatmap_and_delta(
    native_report: dict[str, Any],
    testtime_report: dict[str, Any],
    save_path: Path,
) -> None:
    """2-panel: (Left) 9-model x 4 Native Resolution Accuracy Heatmap; (Right) SE-ResNeXt50 Native vs Test-Time Delta."""
    fig, (ax_hm, ax_delta) = plt.subplots(
        1, 2, figsize=(17.6, 6.8), gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.30}
    )

    mat = np.zeros((len(MODEL_SPECS), len(RESOLUTIONS)), dtype=np.float64)
    labels = []
    for i, (key, disp, *_) in enumerate(MODEL_SPECS):
        labels.append(disp)
        for j, r in enumerate(RESOLUTIONS):
            mat[i, j] = native_report["models"][key][str(r)]["accuracy"] * 100.0

    ax_hm.imshow(mat, cmap="YlGnBu", vmin=10.0, vmax=100.0, aspect="auto")
    ax_hm.set_xticks(range(len(RESOLUTIONS)))
    ax_hm.set_xticklabels([RES_LABELS[r] for r in RESOLUTIONS], fontsize=9.2, fontweight="bold")
    ax_hm.set_yticks(range(len(labels)))
    ax_hm.set_yticklabels(labels, fontsize=9.2)
    ax_hm.set_title(
        "Natively Trained Models — Top-1 Accuracy (%) by Resolution\n(Train & Test at Matching R×R, Primary Split n = 989)",
        fontsize=11.0,
        fontweight="bold",
        pad=10,
    )

    for i in range(len(MODEL_SPECS)):
        for j in range(len(RESOLUTIONS)):
            v = mat[i, j]
            txt_c = "white" if v >= 62.0 else "#0f172a"
            ax_hm.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9.0, fontweight="bold", color=txt_c)
        delta = mat[i, -1] - mat[i, 0]
        d_col = "#065f46" if delta >= 5.0 else ("#475569" if abs(delta) < 1.0 else "#1d4ed8")
        ax_hm.text(len(RESOLUTIONS) - 0.35, i, f"  Δ {delta:+.1f} pp", ha="left", va="center", fontsize=8.6, fontweight="bold", color=d_col)

    ax_hm.set_xlim(-0.5, len(RESOLUTIONS) + 0.55)
    ax_hm.axhline(0.5, color="#0f172a", linewidth=1.2, linestyle="--", alpha=0.8)
    ax_hm.axhline(4.5, color="#64748b", linewidth=0.9, linestyle=":", alpha=0.8)
    ax_hm.spines["right"].set_visible(False)
    ax_hm.spines["top"].set_visible(False)

    # Right Panel: SE-ResNeXt50 Native vs Test-Time Accuracy by Category at 32px & Overall across 32/64/128/288
    cats = [
        ("Overall Top-1\n(32px)", native_report["models"]["seresnext50_ft"]["32"]["accuracy"] * 100, testtime_report["models"]["seresnext50_ft"]["32"]["accuracy"] * 100),
        ("Overall mF1\n(32px)", native_report["models"]["seresnext50_ft"]["32"]["macro_f1"] * 100, testtime_report["models"]["seresnext50_ft"]["32"]["macro_f1"] * 100),
        ("Fruit\n(32px)", native_report["models"]["seresnext50_ft"]["32"]["by_coarse"]["Fruit"]["accuracy"] * 100, testtime_report["models"]["seresnext50_ft"]["32"]["by_coarse"]["Fruit"]["accuracy"] * 100),
        ("Vegetables\n(32px)", native_report["models"]["seresnext50_ft"]["32"]["by_coarse"]["Vegetables"]["accuracy"] * 100, testtime_report["models"]["seresnext50_ft"]["32"]["by_coarse"]["Vegetables"]["accuracy"] * 100),
        ("Packages\n(32px)", native_report["models"]["seresnext50_ft"]["32"]["by_coarse"]["Packages"]["accuracy"] * 100, testtime_report["models"]["seresnext50_ft"]["32"]["by_coarse"]["Packages"]["accuracy"] * 100),
        ("Freiburg\n(32px)", native_report["models"]["seresnext50_ft"]["32"]["by_coarse"]["freiburg"]["accuracy"] * 100, testtime_report["models"]["seresnext50_ft"]["32"]["by_coarse"]["freiburg"]["accuracy"] * 100),
        ("Overall Top-1\n(64px)", native_report["models"]["seresnext50_ft"]["64"]["accuracy"] * 100, testtime_report["models"]["seresnext50_ft"]["64"]["accuracy"] * 100),
        ("Overall Top-1\n(128px)", native_report["models"]["seresnext50_ft"]["128"]["accuracy"] * 100, testtime_report["models"]["seresnext50_ft"]["128"]["accuracy"] * 100),
    ]
    yc = np.arange(len(cats))
    bh = 0.36
    nat_v = [c[1] for c in cats]
    tt_v = [c[2] for c in cats]
    ax_delta.barh(yc + bh / 2, nat_v, bh, color="#059669", label="Trained Natively at R×R")
    ax_delta.barh(yc - bh / 2, tt_v, bh, color="#94a3b8", label="High-Res Model (Test-Time Degraded)")

    for i, (nv, tv) in enumerate(zip(nat_v, tt_v)):
        diff = nv - tv
        diff_c = "#065f46" if diff >= 0 else "#b91c1c"
        ax_delta.text(nv + 1.0, yc[i] + bh / 2, f"{nv:.1f}% ({diff:+.1f})", va="center", fontsize=8.0, fontweight="bold", color=diff_c)
        ax_delta.text(tv + 1.0, yc[i] - bh / 2, f"{tv:.1f}%", va="center", fontsize=7.8, color="#475569")

    ax_delta.set_yticks(yc)
    ax_delta.set_yticklabels([c[0] for c in cats], fontsize=8.6)
    ax_delta.invert_yaxis()
    ax_delta.set_xlim(0, 122)
    ax_delta.set_xlabel("Score (%)", fontsize=9.8, fontweight="bold")
    ax_delta.set_title(
        "SE-ResNeXt50 (IN-1K): Native Training vs. Test-Time Degradation\n(Biggest win at 32px; at 64/128px, ÷32 stem shrinks native grids)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax_delta.grid(axis="x", alpha=0.28)
    ax_delta.legend(loc="lower right", fontsize=8.4)
    ax_delta.spines["top"].set_visible(False)
    ax_delta.spines["right"].set_visible(False)

    fig.suptitle(
        "Native Training Resolution Deep Dive — All Models & Direct Native vs. Test-Time Impact",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.12, top=0.84, wspace=0.32)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves_4res(save_path: Path) -> None:
    """Overlay Val Loss, Val Top-1, and Val Macro-F1 (EMA) across all 4 native SE-ResNeXt50 runs."""
    styles = [
        (32, "Native 32×32 (1×1 final map)", "#ef4444", "-"),
        (64, "Native 64×64 (2×2 final map)", "#f59e0b", "-"),
        (128, "Native 128×128 (4×4 final map)", "#2563eb", "-"),
        (288, "Native 256→288 (9×9 final map)", "#059669", "-"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9))
    for res, lbl, col, ls in styles:
        hist_p = CNN_NATIVE_RUNS[res] / "history.csv"
        if not hist_p.exists():
            continue
        with open(hist_p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ep = [int(r["epoch"]) for r in rows]
        axes[0].plot(ep, [float(r["val_loss_ema"]) for r in rows], label=lbl, color=col, linestyle=ls, linewidth=2.2)
        axes[1].plot(ep, [float(r["val_top1_ema"]) * 100 for r in rows], label=lbl, color=col, linestyle=ls, linewidth=2.2)
        axes[2].plot(ep, [float(r["val_macro_f1_ema"]) * 100 for r in rows], label=lbl, color=col, linestyle=ls, linewidth=2.2)

    axes[0].set_title("Validation Loss (EMA)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[1].set_title("Validation Top-1 Accuracy (EMA, %)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Top-1 (%)")
    axes[2].set_title("Validation Macro-F1 (EMA, %)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Macro-F1 (%)")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.axvline(35.5, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.grid(alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1].legend(loc="lower right", fontsize=8.4)
    fig.suptitle(
        "SE-ResNeXt50 (IN-1K) Convergence Across 4 Native Training Resolutions (40 Epochs, Dotted Line = Cooldown)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate & compare natively-trained models across 4 resolutions.")
    parser.add_argument("--replot-only", action="store_true", help="Re-render charts from cached native_resolution_report.json.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    classes_meta = load_classes_metadata(DATA_CLEAN / "classes.csv")
    train_rows = _read_csv(DATA_CLEAN / "train.csv")
    test_rows = _read_csv(DATA_CLEAN / "test.csv")
    test_csv = DATA_CLEAN / "test.csv"
    report_path = OUT_DIR / "native_resolution_report.json"

    with open(TESTTIME_REPORT_PATH, encoding="utf-8") as f:
        testtime_report = json.load(f)

    if args.replot_only and report_path.exists():
        print("Loading cached native_resolution_report.json...", flush=True)
        with open(report_path, encoding="utf-8") as f:
            native_report = json.load(f)
    else:
        t_start = time.perf_counter()
        print("=== Evaluating Natively-Trained SE-ResNeXt50 (IN-1K) at 32, 64, 128, 288px ===", flush=True)
        cnn_res: dict[str, Any] = {}
        for res in RESOLUTIONS:
            cnn_res[str(res)] = eval_native_cnn_at_res(res, CNN_NATIVE_RUNS[res], test_csv, classes_meta)

        print("\n=== Training & Evaluating Classical ML Natively at 32, 64, 128, 288px ===", flush=True)
        classical_res = eval_native_classical_all(train_rows, test_rows, classes_meta)

        models_out: dict[str, Any] = {"seresnext50_ft": cnn_res}
        models_out.update(classical_res)
        native_report = {
            "split": "primary_test",
            "n_samples": len(test_rows),
            "num_classes": NUM_CLASSES,
            "resolutions": RESOLUTIONS,
            "models": models_out,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(native_report, f, indent=2)
        print(f"Native comparison completed in {time.perf_counter()-t_start:.1f}s", flush=True)

    plot_native_vs_testtime_curves(native_report, testtime_report, OUT_DIR / "native_vs_testtime_curves.png")
    plot_native_heatmap_and_delta(native_report, testtime_report, OUT_DIR / "native_resolution_heatmap.png")
    plot_training_curves_4res(OUT_DIR / "native_training_curves_4res.png")
    print(f"Saved all 3 native resolution comparison charts to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
