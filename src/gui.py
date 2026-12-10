"""Desktop GUI for interactively testing trained GroceryMerged SE-ResNeXt50 models.

Features:
- Switch between Primary (70/20/10) and Store-Disjoint checkpoints (or browse any .pt)
- Open Image (Ctrl+O), Paste from Clipboard (Ctrl+V), or load a Random Test Sample (Space)
- Navigate Prev/Next images in the current folder (Left/Right arrow keys)
- Toggle Horizontal-Flip TTA, auto gray-letterbox cropping, and CPU / GPU (ROCm)
- Top-1 summary card with coarse category & ground-truth match badge + Top-5 confidence bars
"""

from __future__ import annotations

import csv
import random
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import src  # noqa: F401 - initializes ROCm stability defaults before torch import
import torch
from PIL import Image, ImageGrab, ImageTk

from src.predict import GroceryPredictor, PredictionResult

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Clean modern dark slate palette
BG_DARK = "#0f172a"
BG_CARD = "#1e293b"
BG_ELEVATED = "#273449"
BG_BAR_TRACK = "#334155"
FG_PRIMARY = "#f8fafc"
FG_MUTED = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"
BORDER_COLOR = "#334155"


def discover_checkpoints() -> dict[str, Path]:
    presets: dict[str, Path] = {}
    candidates = [
        ("ConvNeXt-V2 Tiny (104 cls, IN-22K, clean)", ROOT / "outputs" / "convnextv2_tiny_clean_primary" / "best.pt"),
        ("SE-ResNeXt-AA-101d (104 cls, IN-12K, clean)", ROOT / "outputs" / "seresnextaa101d_in12k_primary" / "best.pt"),
        ("ConvNeXt-V2 Tiny (104 cls, store-disjoint)", ROOT / "outputs" / "convnextv2_tiny_store_disjoint" / "best.pt"),
        ("SE-ResNeXt50 Primary (104 cls, IN-1K, clean)", ROOT / "outputs" / "seresnext50_clean_primary" / "best.pt"),
        ("SE-ResNeXt50 Raw Baseline (104 cls, original)", ROOT / "outputs" / "seresnext50_raw_baseline" / "best.pt"),
        ("SE-ResNeXt50 Store-Disjoint (104 cls, IN-1K)", ROOT / "outputs" / "seresnext50_store_disjoint" / "best.pt"),
        ("SE-ResNeXt50 From Scratch (104 cls, untrained)", ROOT / "outputs" / "seresnext50_scratch_primary" / "best.pt"),
    ]
    for name, path in candidates:
        if path.is_file():
            presets[name] = path
    return presets


def load_test_samples(checkpoint_label: str) -> list[dict[str, str]]:
    if "store-disjoint" in checkpoint_label.lower():
        csv_path = ROOT / "data_clean" / "splits_store_disjoint" / "merged_test.csv"
    else:
        csv_path = ROOT / "data_clean" / "test.csv"
    if not csv_path.is_file():
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class GroceryClassifierApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("GroceryMerged — Classifier (ConvNeXt-V2 & SE-ResNeXt)")
        self.root.geometry("1120x740")
        self.root.minsize(920, 620)
        self.root.configure(bg=BG_DARK)

        self.checkpoints = discover_checkpoints()
        self.predictor: GroceryPredictor | None = None
        self.is_busy = False

        self.current_pil: Image.Image | None = None
        self.current_path: Path | None = None
        self.current_ground_truth: str | None = None
        self.current_result: PredictionResult | None = None
        self.folder_images: list[Path] = []
        self.folder_index: int = -1
        self._tk_photo: ImageTk.PhotoImage | None = None

        self.test_samples_cache: dict[str, list[dict[str, str]]] = {}

        # Tk variables
        preset_names = list(self.checkpoints.keys())
        self.model_var = tk.StringVar(value=preset_names[0] if preset_names else "")
        self.device_var = tk.StringVar(value="cpu")
        self.tta_var = tk.BooleanVar(value=True)
        self.deletterbox_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="Starting up...")

        self._configure_styles()
        self._build_ui()
        self._bind_shortcuts()

        if self.checkpoints:
            self.root.after(100, self._load_selected_model)
        else:
            self.status_var.set("No checkpoint found under outputs/. Use 'Browse .pt...' to select one.")

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Dark.TFrame", background=BG_DARK)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("Dark.TLabel", background=BG_DARK, foreground=FG_PRIMARY, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.configure(
            "Dark.TCheckbutton",
            background=BG_CARD,
            foreground=FG_PRIMARY,
            font=("Segoe UI", 9),
        )
        style.map("Dark.TCheckbutton", background=[("active", BG_CARD)])
        style.configure(
            "TCombobox",
            fieldbackground=BG_ELEVATED,
            background=BG_ELEVATED,
            foreground=FG_PRIMARY,
            arrowcolor=FG_PRIMARY,
            bordercolor=BORDER_COLOR,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", BG_ELEVATED)],
            foreground=[("readonly", FG_PRIMARY)],
            selectbackground=[("readonly", BG_ELEVATED)],
            selectforeground=[("readonly", FG_PRIMARY)],
        )

    def _make_button(
        self,
        parent: tk.Widget,
        text: str,
        command: Any,
        accent: bool = False,
    ) -> tk.Button:
        bg = "#0284c7" if accent else BG_ELEVATED
        active_bg = "#0369a1" if accent else "#334155"
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=FG_PRIMARY,
            activebackground=active_bg,
            activeforeground=FG_PRIMARY,
            relief="flat",
            bd=0,
            padx=12,
            pady=6,
            cursor="hand2",
            font=("Segoe UI", 9, "bold" if accent else "normal"),
        )

    def _build_ui(self) -> None:
        # ── Top Control Bar ──────────────────────────────────────────────
        top_bar = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        top_bar.pack(fill="x", padx=14, pady=(12, 8))

        row1 = tk.Frame(top_bar, bg=BG_CARD)
        row1.pack(fill="x", padx=12, pady=(10, 6))

        tk.Label(row1, text="Model:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side="left")
        self.model_combo = ttk.Combobox(
            row1,
            textvariable=self.model_var,
            values=list(self.checkpoints.keys()),
            state="readonly",
            width=36,
        )
        self.model_combo.pack(side="left", padx=(6, 8))
        self.model_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_model())

        self._make_button(row1, "Browse .pt...", self._browse_checkpoint).pack(side="left", padx=(0, 14))

        tk.Label(row1, text="Device:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9, "bold")).pack(side="left")
        dev_values = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        self.device_combo = ttk.Combobox(
            row1,
            textvariable=self.device_var,
            values=dev_values,
            state="readonly",
            width=8,
        )
        self.device_combo.pack(side="left", padx=(6, 14))
        self.device_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_model())

        ttk.Checkbutton(
            row1,
            text="Horizontal-Flip TTA",
            variable=self.tta_var,
            style="Dark.TCheckbutton",
            command=self._rerun_current,
        ).pack(side="left", padx=(0, 12))

        ttk.Checkbutton(
            row1,
            text="Auto-strip gray letterbox",
            variable=self.deletterbox_var,
            style="Dark.TCheckbutton",
            command=self._rerun_current,
        ).pack(side="left")

        # ── Action Bar ───────────────────────────────────────────────────
        row2 = tk.Frame(top_bar, bg=BG_CARD)
        row2.pack(fill="x", padx=12, pady=(4, 10))

        self._make_button(row2, "Open Image... (Ctrl+O)", self._open_image, accent=True).pack(side="left", padx=(0, 8))
        self._make_button(row2, "Paste Clipboard (Ctrl+V)", self._paste_clipboard).pack(side="left", padx=(0, 8))
        self._make_button(row2, "Random Test Image (Space)", self._load_random_test).pack(side="left", padx=(0, 16))
        self._make_button(row2, "◀ Prev", self._prev_in_folder).pack(side="left", padx=(0, 4))
        self._make_button(row2, "Next ▶", self._next_in_folder).pack(side="left")

        # ── Main Content Split ───────────────────────────────────────────
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(fill="both", expand=True, padx=14, pady=4)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        # Left: Image Preview Card
        left_card = tk.Frame(main, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        self.image_canvas = tk.Canvas(left_card, bg="#0b1220", highlightthickness=0)
        self.image_canvas.pack(fill="both", expand=True, padx=10, pady=(10, 6))
        self.image_canvas.bind("<Configure>", lambda _e: self._render_preview())
        self.image_canvas.create_text(
            260,
            240,
            text="Open an image, paste from clipboard (Ctrl+V),\nor press Space for a random test image",
            fill=FG_MUTED,
            font=("Segoe UI", 11),
            justify="center",
            tags="placeholder",
        )

        self.image_info_var = tk.StringVar(value="No image loaded")
        tk.Label(
            left_card,
            textvariable=self.image_info_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Consolas", 9),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 10))

        # Right: Prediction Card
        right_card = tk.Frame(main, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew")

        # Top-1 Hero section
        hero = tk.Frame(right_card, bg=BG_ELEVATED)
        hero.pack(fill="x", padx=14, pady=(14, 10))

        tk.Label(
            hero,
            text="TOP-1 PREDICTION",
            bg=BG_ELEVATED,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill="x", padx=12, pady=(10, 2))

        self.top1_label_var = tk.StringVar(value="—")
        tk.Label(
            hero,
            textvariable=self.top1_label_var,
            bg=BG_ELEVATED,
            fg=FG_PRIMARY,
            font=("Segoe UI", 18, "bold"),
            anchor="w",
            wraplength=360,
            justify="left",
        ).pack(fill="x", padx=12, pady=(0, 4))

        meta_row = tk.Frame(hero, bg=BG_ELEVATED)
        meta_row.pack(fill="x", padx=12, pady=(0, 10))

        self.top1_conf_var = tk.StringVar(value="")
        tk.Label(
            meta_row,
            textvariable=self.top1_conf_var,
            bg=BG_ELEVATED,
            fg=ACCENT_GREEN,
            font=("Consolas", 12, "bold"),
        ).pack(side="left", padx=(0, 12))

        self.top1_meta_var = tk.StringVar(value="")
        tk.Label(
            meta_row,
            textvariable=self.top1_meta_var,
            bg=BG_ELEVATED,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
        ).pack(side="left")

        # Ground-truth badge (shown for test samples or class-folder images)
        self.gt_frame = tk.Frame(right_card, bg=BG_CARD)
        self.gt_frame.pack(fill="x", padx=14, pady=(0, 10))
        self.gt_label = tk.Label(
            self.gt_frame,
            text="",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=8,
            pady=4,
        )
        self.gt_label.pack(fill="x")

        # Top-5 Predictions List
        tk.Label(
            right_card,
            text="TOP-5 PREDICTIONS",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill="x", padx=14, pady=(4, 6))

        self.topk_rows: list[tuple[tk.StringVar, tk.StringVar, tk.Canvas]] = []
        bars_frame = tk.Frame(right_card, bg=BG_CARD)
        bars_frame.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        for i in range(5):
            row_box = tk.Frame(bars_frame, bg=BG_CARD)
            row_box.pack(fill="x", pady=6)

            header = tk.Frame(row_box, bg=BG_CARD)
            header.pack(fill="x")

            name_var = tk.StringVar(value=f"{i + 1}. —")
            pct_var = tk.StringVar(value="0.0%")

            tk.Label(
                header,
                textvariable=name_var,
                bg=BG_CARD,
                fg=FG_PRIMARY if i == 0 else "#cbd5e1",
                font=("Segoe UI", 10, "bold" if i == 0 else "normal"),
                anchor="w",
            ).pack(side="left", fill="x", expand=True)

            tk.Label(
                header,
                textvariable=pct_var,
                bg=BG_CARD,
                fg=ACCENT_GREEN if i == 0 else ACCENT_BLUE,
                font=("Consolas", 10, "bold" if i == 0 else "normal"),
                anchor="e",
            ).pack(side="right")

            bar_canvas = tk.Canvas(row_box, height=10, bg=BG_BAR_TRACK, highlightthickness=0)
            bar_canvas.pack(fill="x", pady=(4, 0))
            self.topk_rows.append((name_var, pct_var, bar_canvas))

        # Latency footer inside right card
        self.latency_var = tk.StringVar(value="")
        tk.Label(
            right_card,
            textvariable=self.latency_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Consolas", 9),
            anchor="w",
        ).pack(fill="x", padx=14, pady=(0, 12))

        # ── Bottom Status Bar ────────────────────────────────────────────
        status_bar = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER_COLOR, highlightthickness=1)
        status_bar.pack(fill="x", padx=14, pady=(4, 10))
        tk.Label(
            status_bar,
            textvariable=self.status_var,
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(fill="x", padx=10, pady=5)

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Control-o>", lambda _e: self._open_image())
        self.root.bind("<Control-v>", lambda _e: self._paste_clipboard())
        self.root.bind("<space>", lambda _e: self._load_random_test())
        self.root.bind("<Left>", lambda _e: self._prev_in_folder())
        self.root.bind("<Right>", lambda _e: self._next_in_folder())

    def _browse_checkpoint(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select SE-ResNeXt50 Checkpoint",
            initialdir=str(ROOT / "outputs"),
            filetypes=[("PyTorch Checkpoint", "*.pt *.pth"), ("All Files", "*.*")],
        )
        if not chosen:
            return
        p = Path(chosen)
        label = f"Custom ({p.parent.name}/{p.name})"
        self.checkpoints[label] = p
        self.model_combo["values"] = list(self.checkpoints.keys())
        self.model_var.set(label)
        self._load_selected_model()

    def _load_selected_model(self) -> None:
        name = self.model_var.get()
        ckpt_path = self.checkpoints.get(name)
        if ckpt_path is None or not ckpt_path.is_file():
            self.status_var.set("Checkpoint file not found.")
            return
        device = self.device_var.get()
        self.is_busy = True
        self.status_var.set(f"Loading {name} on {device.upper()}...")

        def _worker() -> None:
            try:
                pred = GroceryPredictor(ckpt_path, device=device)
                self.root.after(0, lambda: self._on_model_loaded(name, pred))
            except Exception as exc:
                self.root.after(0, lambda: self._on_error(f"Failed to load model: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_model_loaded(self, name: str, predictor: GroceryPredictor) -> None:
        self.predictor = predictor
        self.is_busy = False
        val_f1 = (
            f" | Val mF1: {predictor.best_val_macro_f1 * 100:.2f}%"
            if predictor.best_val_macro_f1 is not None
            else ""
        )
        self.status_var.set(
            f"Ready — {name} | {predictor.model_name} ({predictor.eval_img_size}x{predictor.eval_img_size}) "
            f"on {predictor.device_name}{val_f1}"
        )
        if self.current_pil is not None:
            self._run_inference()

    def _open_image(self) -> None:
        initial = str(ROOT / "data_clean" / "test") if (ROOT / "data_clean" / "test").is_dir() else str(ROOT)
        chosen = filedialog.askopenfilename(
            title="Select Grocery Image",
            initialdir=initial,
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All Files", "*.*")],
        )
        if not chosen:
            return
        self._load_image_from_path(Path(chosen), ground_truth=None)

    def _load_image_from_path(self, path: Path, ground_truth: str | None = None) -> None:
        try:
            with Image.open(path) as im:
                pil_img = im.convert("RGB")
        except Exception as exc:
            messagebox.showerror("Image Error", f"Could not open image:\n{path}\n\n{exc}")
            return

        # Populate folder navigation list
        siblings = sorted(
            p for p in path.parent.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        self.folder_images = siblings
        try:
            self.folder_index = siblings.index(path)
        except ValueError:
            self.folder_index = -1

        # Infer ground truth if image lives inside a known class folder
        if ground_truth is None and self.predictor is not None:
            known_labels = {m["label"] for m in self.predictor.classes_meta.values()}
            if path.parent.name in known_labels:
                ground_truth = path.parent.name

        self.current_pil = pil_img
        self.current_path = path
        self.current_ground_truth = ground_truth
        self._run_inference()

    def _paste_clipboard(self) -> None:
        try:
            clip = ImageGrab.grabclipboard()
        except Exception as exc:
            messagebox.showwarning("Clipboard", f"Could not read clipboard: {exc}")
            return

        if isinstance(clip, Image.Image):
            self.current_pil = clip.convert("RGB")
            self.current_path = None
            self.current_ground_truth = None
            self.folder_images = []
            self.folder_index = -1
            self._run_inference()
        elif isinstance(clip, list) and clip:
            first = Path(clip[0])
            if first.is_file() and first.suffix.lower() in IMAGE_EXTS:
                self._load_image_from_path(first)
                return
            messagebox.showinfo("Clipboard", "Clipboard contains files, but not a supported image.")
        else:
            messagebox.showinfo("Clipboard", "No image found in clipboard. Copy an image first (or use Win+Shift+S).")

    def _load_random_test(self) -> None:
        name = self.model_var.get()
        if name not in self.test_samples_cache:
            self.test_samples_cache[name] = load_test_samples(name)
        samples = self.test_samples_cache[name]
        if not samples:
            messagebox.showinfo("Test Set", "No test CSV found under data_clean/.")
            return
        row = random.choice(samples)
        img_path = ROOT / "data_clean" / row["rel_path"]
        if not img_path.is_file():
            messagebox.showwarning("Missing File", f"File not found: {img_path}")
            return
        self._load_image_from_path(img_path, ground_truth=row["label"])

    def _prev_in_folder(self) -> None:
        if not self.folder_images or self.folder_index <= 0:
            return
        self.folder_index -= 1
        self._load_image_from_path(self.folder_images[self.folder_index])

    def _next_in_folder(self) -> None:
        if not self.folder_images or self.folder_index < 0 or self.folder_index >= len(self.folder_images) - 1:
            return
        self.folder_index += 1
        self._load_image_from_path(self.folder_images[self.folder_index])

    def _rerun_current(self) -> None:
        if self.current_pil is not None and self.predictor is not None and not self.is_busy:
            self._run_inference()

    def _run_inference(self) -> None:
        if self.predictor is None or self.current_pil is None or self.is_busy:
            return
        self.is_busy = True
        img_copy = self.current_pil.copy()
        tta = self.tta_var.get()
        deletterbox = self.deletterbox_var.get()
        predictor = self.predictor
        self.status_var.set("Running inference...")

        def _worker() -> None:
            try:
                res = predictor.predict(img_copy, topk=5, tta=tta, auto_deletterbox=deletterbox)
                self.root.after(0, lambda: self._on_prediction(res))
            except Exception as exc:
                self.root.after(0, lambda: self._on_error(f"Inference failed: {exc}"))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_prediction(self, res: PredictionResult) -> None:
        self.is_busy = False
        self.current_result = res
        self._render_preview()

        top1 = res.predictions[0]
        self.top1_label_var.set(top1.label)
        self.top1_conf_var.set(f"{top1.probability * 100:.2f}%")
        self.top1_meta_var.set(f"{top1.coarse}  •  {top1.source}")

        # Ground truth indicator
        if self.current_ground_truth:
            is_match = top1.label == self.current_ground_truth
            if is_match:
                self.gt_label.configure(
                    text=f"✓ MATCH — Ground truth: {self.current_ground_truth}",
                    bg="#14532d",
                    fg="#bbf7d0",
                )
            else:
                self.gt_label.configure(
                    text=f"✗ MISMATCH — Ground truth: {self.current_ground_truth}",
                    bg="#7f1d1d",
                    fg="#fecaca",
                )
        else:
            self.gt_label.configure(text="", bg=BG_CARD, fg=FG_MUTED)

        # Update Top-5 bars
        for i, (name_var, pct_var, bar_canvas) in enumerate(self.topk_rows):
            if i < len(res.predictions):
                item = res.predictions[i]
                name_var.set(f"{item.rank}. {item.label}")
                pct_var.set(f"{item.probability * 100:5.2f}%")
                self._draw_bar(bar_canvas, item.probability, ACCENT_GREEN if i == 0 else ACCENT_BLUE)
            else:
                name_var.set("")
                pct_var.set("")
                self._draw_bar(bar_canvas, 0.0, ACCENT_BLUE)

        # Update footers
        fname = self.current_path.name if self.current_path else "Clipboard Image"
        nav = (
            f" [{self.folder_index + 1}/{len(self.folder_images)}]"
            if self.folder_images and self.folder_index >= 0
            else ""
        )
        crop_note = (
            f" → cropped {res.processed_size[0]}x{res.processed_size[1]}"
            if res.was_deletterboxed
            else ""
        )
        self.image_info_var.set(f"{fname}{nav}  |  {res.orig_size[0]}x{res.orig_size[1]}{crop_note}")
        self.latency_var.set(
            f"Latency: {res.elapsed_ms:.1f} ms  |  Device: {res.device_name}  |  TTA: {'ON' if res.tta else 'OFF'}"
        )
        if self.predictor is not None:
            self.status_var.set(
                f"Ready — {self.model_var.get()} on {self.predictor.device_name}"
            )

    def _draw_bar(self, canvas: tk.Canvas, fraction: float, color: str) -> None:
        canvas.delete("all")
        canvas.update_idletasks()
        w = max(canvas.winfo_width(), 240)
        h = max(canvas.winfo_height(), 10)
        fill_w = max(0, min(w, int(round(w * fraction))))
        if fill_w > 0:
            canvas.create_rectangle(0, 0, fill_w, h, fill=color, outline="")

    def _render_preview(self) -> None:
        if self.current_result is not None:
            img = self.current_result.processed_image
        elif self.current_pil is not None:
            img = self.current_pil
        else:
            return

        cw = max(self.image_canvas.winfo_width(), 300)
        ch = max(self.image_canvas.winfo_height(), 300)
        pad = 20
        avail_w = max(64, cw - pad)
        avail_h = max(64, ch - pad)

        iw, ih = img.size
        scale = min(avail_w / iw, avail_h / ih)
        new_w = max(1, int(round(iw * scale)))
        new_h = max(1, int(round(ih * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        self._tk_photo = ImageTk.PhotoImage(resized)
        self.image_canvas.delete("all")
        self.image_canvas.create_image(cw // 2, ch // 2, image=self._tk_photo, anchor="center")

    def _on_error(self, message: str) -> None:
        self.is_busy = False
        self.status_var.set(message)
        messagebox.showerror("Error", message)


def main() -> None:
    root = tk.Tk()
    GroceryClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
