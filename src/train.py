"""Training driver for SE-ResNeXt50 on GroceryMerged (AMD RX 9070 ROCm / CUDA / CPU)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from torch.utils.data import DataLoader

from src.dataset import (
    EVAL_CROP_MODES,
    TRAIN_CROP_MODES,
    BackgroundPrefetchLoader,
    GroceryCSVDataset,
    build_eval_transforms,
    build_sqrt_sampler,
    build_train_transforms,
    load_classes_metadata,
)
from src.eval import evaluate_model, resolve_amp_dtype, save_eval_outputs
from src.experiment import archive_training_reports, file_sha256, reserve_run_dir, snapshot_data, utc_now
from src.model import (
    DEFAULT_MODEL_NAME,
    build_ema,
    build_param_groups,
    create_seresnext50,
    resolve_model_norm,
)


def _safe_torch_save(obj: Any, path: Path, retries: int = 6) -> None:
    """Atomically save a PyTorch checkpoint with retry for Windows file locks (error 1224)."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    for attempt in range(retries):
        try:
            os.replace(tmp_path, path)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_lr_scale(step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.01) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def set_optimizer_lr(optimizer: torch.optim.Optimizer, base_lrs: list[float], scale: float) -> None:
    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = base_lr * scale


def save_training_curves(history: list[dict[str, Any]], save_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val_loss_raw"] for h in history], label="Val Loss (raw)")
    axes[0].plot(epochs, [h["val_loss_ema"] for h in history], label="Val Loss (EMA)", linestyle="--")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [h["val_top1_raw"] * 100 for h in history], label="Val Top-1 (raw)")
    axes[1].plot(epochs, [h["val_top1_ema"] * 100 for h in history], label="Val Top-1 (EMA)", linestyle="--")
    axes[1].set_title("Val Top-1 Accuracy (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, [h["val_macro_f1_raw"] * 100 for h in history], label="Val Macro-F1 (raw)")
    axes[2].plot(epochs, [h["val_macro_f1_ema"] * 100 for h in history], label="Val Macro-F1 (EMA)", linestyle="--")
    axes[2].set_title("Val Macro-F1 (%)")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def train_one_epoch(
    model: nn.Module,
    ema: Any,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    base_lrs: list[float],
    criterion_mix: nn.Module,
    criterion_clean: nn.Module,
    mixup_fn: Mixup | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    scaler: torch.amp.GradScaler | None,
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    grad_clip: float,
    grad_accum: int = 1,
    sync_step: bool = False,
    log_interval: int = 0,
    epoch_num: int = 1,
    max_steps: int | None = None,
) -> tuple[float, int]:
    model.train()
    running_loss = 0.0
    total_samples = 0
    num_batches = max_steps if max_steps is not None else len(loader)
    optimizer.zero_grad(set_to_none=True)
    t_log = time.perf_counter()
    steps_since_log = 0

    for step_in_epoch, (images, targets) in enumerate(loader):
        if max_steps is not None and step_in_epoch >= max_steps:
            break

        is_accum_boundary = ((step_in_epoch + 1) % grad_accum == 0) or ((step_in_epoch + 1) == num_batches)
        if step_in_epoch % grad_accum == 0:
            lr_scale = compute_lr_scale(global_step, total_steps, warmup_steps)
            set_optimizer_lr(optimizer, base_lrs, lr_scale)

        images = images.to(device, non_blocking=False)
        targets = targets.to(device, non_blocking=False)
        batch_size = int(targets.size(0))

        use_mix = mixup_fn is not None and (batch_size % 2 == 0)
        if use_mix:
            images, targets_mix = mixup_fn(images, targets)
            criterion = criterion_mix
            loss_targets = targets_mix
        else:
            criterion = criterion_clean
            loss_targets = targets

        amp_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )
        with amp_ctx:
            logits = model(images)
            raw_loss = criterion(logits, loss_targets)
            loss = raw_loss / grad_accum

        if not torch.isfinite(raw_loss):
            print(f"  [WARN E{epoch_num:02d} step {step_in_epoch+1}] non-finite loss detected; skipping microstep", flush=True)
            optimizer.zero_grad(set_to_none=True)
            continue

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if is_accum_boundary:
                if grad_clip > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
                global_step += 1
        else:
            loss.backward()
            if is_accum_boundary:
                grad_ok = True
                if grad_clip > 0.0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    grad_ok = bool(torch.isfinite(grad_norm))
                if grad_ok:
                    optimizer.step()
                    if ema is not None:
                        ema.update(model)
                else:
                    print(f"  [WARN E{epoch_num:02d} step {step_in_epoch+1}] non-finite grad norm; skipping optimizer step", flush=True)
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        if sync_step and device.type == "cuda":
            torch.cuda.synchronize()

        running_loss += float(raw_loss.item()) * batch_size
        total_samples += batch_size
        steps_since_log += 1

        if log_interval > 0 and ((step_in_epoch + 1) % log_interval == 0):
            ms_per_step = 1000.0 * (time.perf_counter() - t_log) / max(1, steps_since_log)
            print(
                f"  [E{epoch_num:02d} {step_in_epoch+1:03d}/{num_batches:03d}] "
                f"loss={running_loss/max(1,total_samples):.4f} | {ms_per_step:.0f} ms/microstep",
                flush=True,
            )
            t_log = time.perf_counter()
            steps_since_log = 0

    return running_loss / max(1, total_samples), global_step


def train(args: argparse.Namespace) -> dict[str, Any]:
    started_at = utc_now()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        # Keep benchmark=False on AMD ROCm gfx1201 to avoid MIOpen EvaluateInvokers stalls
        torch.backends.cudnn.benchmark = False
    amp_dtype = resolve_amp_dtype(args.amp, device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    resuming = args.resume is not None and args.resume.is_file()
    if resuming:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        archive_training_reports(args.output_dir)
    else:
        args.output_dir = reserve_run_dir(args.output_dir)
    print(f"Run directory: {args.output_dir}", flush=True)

    train_csv = args.data_dir / f"{args.split_prefix}train.csv"
    val_csv = args.data_dir / f"{args.split_prefix}val.csv"
    test_csv = args.data_dir / f"{args.split_prefix}test.csv"
    classes_csv = args.data_dir / f"{args.split_prefix}classes.csv"
    if not classes_csv.exists():
        classes_csv = args.data_dir / "classes.csv"

    classes_meta = load_classes_metadata(classes_csv)
    num_classes = len(classes_meta)

    model = create_seresnext50(
        model_name=args.model,
        num_classes=num_classes,
        pretrained=args.pretrained,
        drop_rate=args.drop_rate,
        drop_path_rate=args.drop_path_rate,
    )
    norm_mean, norm_std = resolve_model_norm(model)
    model.to(device)
    ema = build_ema(model, decay=args.ema_decay, device=device)

    train_crop_mode = getattr(args, "train_crop_mode", "random")
    eval_crop_mode = args.eval_crop_mode or ("fit" if train_crop_mode == "fit" else "squash")
    train_tf = build_train_transforms(
        img_size=args.img_size,
        mean=norm_mean,
        std=norm_std,
        crop_mode=train_crop_mode,
    )
    eval_tf = build_eval_transforms(
        img_size=args.eval_img_size,
        crop_mode=eval_crop_mode,
        mean=norm_mean,
        std=norm_std,
    )

    train_ds = GroceryCSVDataset(args.data_dir, train_csv, transform=train_tf, only_originals=not args.include_aug)
    val_ds = GroceryCSVDataset(args.data_dir, val_csv, transform=eval_tf, only_originals=True)
    test_ds = GroceryCSVDataset(args.data_dir, test_csv, transform=eval_tf, only_originals=True)
    datasets = {
        name: snapshot_data(
            args.data_dir, dataset.csv_path, classes_csv, dataset.rows, args.output_dir / f"{name}_data.csv"
        )
        for name, dataset in (("train", train_ds), ("val", val_ds), ("test", test_ds))
    }

    sampler = build_sqrt_sampler(train_ds.labels, power=args.sampler_power, seed=args.seed) if args.sampler == "sqrt" else None
    drop_last = (args.mixup > 0 or args.cutmix > 0) and (len(train_ds) >= args.batch_size)

    use_pin_memory = bool(args.pin_memory and device.type == "cuda")
    sync_step = bool(args.sync_step or (device.type == "cuda" and getattr(torch.version, "hip", None) is not None))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        drop_last=drop_last,
        num_workers=args.num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    eval_loader_kwargs: dict[str, Any] = {
        "num_workers": args.num_workers,
        "pin_memory": use_pin_memory,
    }
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **eval_loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **eval_loader_kwargs)
    if args.num_workers == 0:
        train_loader = BackgroundPrefetchLoader(train_loader, prefetch=2)  # type: ignore[assignment]
        val_loader = BackgroundPrefetchLoader(val_loader, prefetch=2)  # type: ignore[assignment]
        test_loader = BackgroundPrefetchLoader(test_loader, prefetch=2)  # type: ignore[assignment]

    param_groups = build_param_groups(
        model,
        lr=args.lr,
        head_lr_mult=args.head_lr_mult,
        weight_decay=args.weight_decay,
    )
    base_lrs = [pg["lr"] for pg in param_groups]
    optimizer = torch.optim.AdamW(param_groups)

    mixup_fn: Mixup | None = None
    if args.mixup > 0.0 or args.cutmix > 0.0:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            prob=args.mixup_prob,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=args.label_smoothing,
            num_classes=num_classes,
        )
    criterion_mix = SoftTargetCrossEntropy()
    criterion_clean = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    config = {
        "note": getattr(args, "note", ""),
        "started_at_utc": started_at,
        "model": args.model,
        "pretrained": args.pretrained,
        "num_classes": num_classes,
        "data_dir": str(args.data_dir),
        "split_prefix": args.split_prefix,
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "test_csv": str(test_csv),
        "classes_csv": str(classes_csv),
        "datasets": datasets,
        "include_aug": args.include_aug,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "cooldown_epochs": args.cooldown_epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_steps_per_epoch": args.max_steps_per_epoch,
        "num_workers": args.num_workers,
        "pin_memory": use_pin_memory,
        "sync_step": sync_step,
        "resumed_from": str(args.resume.resolve()) if resuming else None,
        "resume_checkpoint_sha256": file_sha256(args.resume) if resuming else None,
        "img_size": args.img_size,
        "train_crop_mode": train_crop_mode,
        "eval_img_size": args.eval_img_size,
        "eval_crop_mode": eval_crop_mode,
        "lr": args.lr,
        "head_lr_mult": args.head_lr_mult,
        "weight_decay": args.weight_decay,
        "drop_rate": args.drop_rate,
        "drop_path_rate": args.drop_path_rate,
        "ema_decay": args.ema_decay,
        "sampler": args.sampler,
        "sampler_power": args.sampler_power,
        "mixup": args.mixup,
        "cutmix": args.cutmix,
        "mixup_prob": args.mixup_prob,
        "label_smoothing": args.label_smoothing,
        "grad_clip": args.grad_clip,
        "amp": args.amp,
        "amp_resolved": str(amp_dtype),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "norm_mean": list(norm_mean),
        "norm_std": list(norm_std),
        "seed": args.seed,
    }
    with open(args.output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    start_epoch = 1
    best_val_macro_f1 = -1.0
    best_source = "raw"
    best_epoch = 0
    history: list[dict[str, Any]] = []
    global_step = 0

    if resuming:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "ema_state_dict" in ckpt:
            ema.module.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_macro_f1 = float(ckpt.get("best_val_macro_f1", -1.0))
        best_source = ckpt.get("best_source", "raw")
        best_epoch = int(ckpt.get("best_epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        history = ckpt.get("history", [])
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best val macro-F1={best_val_macro_f1:.4f})")

    micro_steps_per_epoch = args.max_steps_per_epoch or len(train_loader)
    opt_steps_per_epoch = math.ceil(micro_steps_per_epoch / max(1, args.grad_accum))
    total_steps = args.epochs * opt_steps_per_epoch
    warmup_steps = args.warmup_epochs * opt_steps_per_epoch

    print(
        f"Training {args.model} on {config['device']} | amp={amp_dtype} | "
        f"bs={args.batch_size}x{args.grad_accum}={args.batch_size*args.grad_accum} | "
        f"train_img={args.img_size}/{train_crop_mode} eval_img={args.eval_img_size}/{eval_crop_mode} | "
        f"sync_step={sync_step} pin_mem={use_pin_memory} | "
        f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, classes={num_classes}",
        flush=True,
    )

    t0_all = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        in_cooldown = args.cooldown_epochs > 0 and epoch > (args.epochs - args.cooldown_epochs)
        active_mixup = None if in_cooldown else mixup_fn

        train_loss, global_step = train_one_epoch(
            model=model,
            ema=ema,
            loader=train_loader,
            optimizer=optimizer,
            base_lrs=base_lrs,
            criterion_mix=criterion_mix,
            criterion_clean=criterion_clean,
            mixup_fn=active_mixup,
            device=device,
            amp_dtype=amp_dtype,
            scaler=scaler,
            global_step=global_step,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            grad_clip=args.grad_clip,
            grad_accum=args.grad_accum,
            sync_step=sync_step,
            log_interval=args.log_interval,
            epoch_num=epoch,
            max_steps=args.max_steps_per_epoch,
        )

        raw_eval = evaluate_model(model, val_loader, device, amp_dtype, classes_meta, tta=False)["summary"]
        ema_eval = evaluate_model(ema.module, val_loader, device, amp_dtype, classes_meta, tta=False)["summary"]

        epoch_sec = time.perf_counter() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "lr_backbone": round(cur_lr, 8),
            "cooldown": int(in_cooldown),
            "train_loss": round(train_loss, 5),
            "val_loss_raw": raw_eval["loss"],
            "val_top1_raw": raw_eval["top1"],
            "val_top5_raw": raw_eval["top5"],
            "val_macro_f1_raw": raw_eval["macro_f1"],
            "val_loss_ema": ema_eval["loss"],
            "val_top1_ema": ema_eval["top1"],
            "val_top5_ema": ema_eval["top5"],
            "val_macro_f1_ema": ema_eval["macro_f1"],
            "val_klasson_f1_raw": raw_eval["by_source"].get("klasson", {}).get("macro_f1", 0.0),
            "val_freiburg_f1_raw": raw_eval["by_source"].get("freiburg", {}).get("macro_f1", 0.0),
            "val_klasson_f1_ema": ema_eval["by_source"].get("klasson", {}).get("macro_f1", 0.0),
            "val_freiburg_f1_ema": ema_eval["by_source"].get("freiburg", {}).get("macro_f1", 0.0),
            "epoch_sec": round(epoch_sec, 1),
        }
        history.append(row)

        # Pick winning weights (raw vs EMA) by Val Macro-F1
        cand_source = "ema" if ema_eval["macro_f1"] >= raw_eval["macro_f1"] else "raw"
        cand_eval = ema_eval if cand_source == "ema" else raw_eval
        cand_f1 = cand_eval["macro_f1"]
        is_best = cand_f1 > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = cand_f1
            best_source = cand_source
            best_epoch = epoch
            best_weights = ema.module.state_dict() if cand_source == "ema" else model.state_dict()
            _safe_torch_save(
                {
                    "epoch": epoch,
                    "best_source": best_source,
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_val_summary": cand_eval,
                    "model_state_dict": best_weights,
                    "config": config,
                },
                args.output_dir / "best.pt",
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        _safe_torch_save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "best_val_macro_f1": best_val_macro_f1,
                "best_source": best_source,
                "best_epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.module.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "config": config,
            },
            args.output_dir / "last.pt",
        )

        with open(args.output_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        star = " *BEST*" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({epoch_sec:4.1f}s) | lr={cur_lr:.2e} | "
            f"loss={train_loss:.4f} | "
            f"raw[top1={raw_eval['top1']*100:5.2f}%, mF1={raw_eval['macro_f1']*100:5.2f}%] | "
            f"ema[top1={ema_eval['top1']*100:5.2f}%, mF1={ema_eval['macro_f1']*100:5.2f}%]{star}",
            flush=True,
        )

    total_time = time.perf_counter() - t0_all
    if history:
        save_training_curves(history, args.output_dir / "training_curves.png")

    # Final evaluation of best checkpoint on val and test (standard + hflip TTA)
    best_path = args.output_dir / "best.pt"
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)

    val_best_res = evaluate_model(model, val_loader, device, amp_dtype, classes_meta, tta=False, rows=val_ds.rows)
    test_std_res = evaluate_model(model, test_loader, device, amp_dtype, classes_meta, tta=False, rows=test_ds.rows)
    test_tta_res = evaluate_model(model, test_loader, device, amp_dtype, classes_meta, tta=True, rows=test_ds.rows)

    checkpoint = {
        "path": str(best_path.resolve()),
        "sha256": file_sha256(best_path),
        "epoch": best_ckpt.get("epoch"),
        "weight_source": best_ckpt.get("best_source"),
    }
    settings = {
        key: config[key]
        for key in (
            "model", "eval_img_size", "eval_crop_mode", "norm_mean", "norm_std",
            "batch_size", "num_workers", "pin_memory", "amp_resolved", "device",
        )
    }
    settings["amp_requested"] = config["amp"]
    for prefix, split, result in (
        ("val_best", "val", val_best_res), ("test_std", "test", test_std_res), ("test_tta", "test", test_tta_res)
    ):
        run = {
            "note": config["note"],
            "started_at_utc": started_at,
            "checkpoint": checkpoint,
            "dataset": datasets[split],
            "settings": {**settings, "tta": result["summary"]["tta"]},
        }
        save_eval_outputs(result, args.output_dir, prefix=prefix, run=run)

    final_report = {
        "total_train_sec": round(total_time, 1),
        "best_epoch": best_epoch,
        "best_source": best_source,
        "val_best": val_best_res["summary"],
        "test_std": test_std_res["summary"],
        "test_tta": test_tta_res["summary"],
    }
    with open(args.output_dir / "final_report.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    print(
        f"\nDone in {total_time/60:.1f} min | Best epoch={best_epoch} ({best_source}) | "
        f"Val mF1={val_best_res['summary']['macro_f1']*100:.2f}% | "
        f"Test std: Top-1={test_std_res['summary']['top1']*100:.2f}%, mF1={test_std_res['summary']['macro_f1']*100:.2f}% | "
        f"Test TTA: Top-1={test_tta_res['summary']['top1']*100:.2f}%, mF1={test_tta_res['summary']['macro_f1']*100:.2f}%",
        flush=True,
    )
    return final_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SE-ResNeXt50 on GroceryMerged.")
    p.add_argument("--data-dir", type=Path, default=Path("data_clean"))
    p.add_argument("--split-prefix", type=str, default="", help="Prefix for split CSVs (e.g. 'splits_store_disjoint/merged_')")
    p.add_argument("--include-aug", action="store_true", help="Include is_aug==1 rows if present in train CSV")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.set_defaults(pretrained=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--cooldown-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument(
        "--train-crop-mode",
        choices=TRAIN_CROP_MODES,
        default="random",
        help="Use fit to preserve the full image and its aspect ratio during resize.",
    )
    p.add_argument("--eval-img-size", type=int, default=288)
    p.add_argument(
        "--eval-crop-mode",
        choices=EVAL_CROP_MODES,
        help="Defaults to fit with --train-crop-mode fit, or squash with random training crops.",
    )
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--head-lr-mult", type=float, default=10.0)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--drop-rate", type=float, default=0.2)
    p.add_argument("--drop-path-rate", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--sampler", type=str, default="sqrt", choices=["sqrt", "none"])
    p.add_argument("--sampler-power", type=float, default=0.5)
    p.add_argument("--mixup", type=float, default=0.2)
    p.add_argument("--cutmix", type=float, default=0.5)
    p.add_argument("--mixup-prob", type=float, default=0.5)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--sync-step", action="store_true")
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--max-steps-per-epoch", type=int, default=None, help="Optional cap for fast smoke tests")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/seresnext50_clean_primary"))
    p.add_argument("--note", default="", help="Describe what changed in this training iteration.")
    return p.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
