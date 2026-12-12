"""PyTorch Dataset, color-safe augmentations, and balanced sampling for GroceryMerged."""

from __future__ import annotations

import csv
import math
import queue
import random
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRAIN_CROP_MODES = ("random", "fit")
EVAL_CROP_MODES = ("squash", "center", "fit")


class FitToSquare:
    """Resize the full image proportionally and fill the remaining space from its edges."""

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError(f"Image size must be positive, got {size}.")
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        width, height = img.size
        scale = self.size / max(width, height)
        resized_w = max(1, round(width * scale))
        resized_h = max(1, round(height * scale))
        resized = TF.resize(img, [resized_h, resized_w], interpolation=InterpolationMode.BICUBIC)

        pad_w = self.size - resized_w
        pad_h = self.size - resized_h
        if pad_w == 0 and pad_h == 0:
            return resized
        left, top = pad_w // 2, pad_h // 2
        return TF.pad(resized, [left, top, pad_w - left, pad_h - top], padding_mode="edge")


class ReflectRandomRotation:
    """Rotate a PIL image using reflection padding so no black corners appear."""

    def __init__(self, degrees: float = 15.0, p: float = 0.5) -> None:
        self.degrees = float(degrees)
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.degrees <= 0.0 or random.random() >= self.p:
            return img
        w, h = img.size
        angle = random.uniform(-self.degrees, self.degrees)
        rad = math.radians(abs(angle))
        # Exact padding needed so rotated corners stay inside reflected canvas
        pad_x = int(math.ceil(0.5 * (w * math.cos(rad) + h * math.sin(rad) - w))) + 2
        pad_y = int(math.ceil(0.5 * (h * math.cos(rad) + w * math.sin(rad) - h))) + 2
        pad_x = max(0, min(pad_x, w - 1))
        pad_y = max(0, min(pad_y, h - 1))
        if pad_x == 0 and pad_y == 0:
            return img
        padded = TF.pad(img, [pad_x, pad_y, pad_x, pad_y], padding_mode="reflect")
        rotated = TF.rotate(padded, angle=angle, interpolation=InterpolationMode.BILINEAR)
        return TF.center_crop(rotated, [h, w])

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(degrees={self.degrees}, p={self.p})"


def build_train_transforms(
    img_size: int = 256,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    *,
    crop_mode: str = "random",
) -> transforms.Compose:
    """Color-safe training augmentations tailored for fine-grained grocery items.

    Uses hue=0.0 to preserve class-critical colors (bell peppers, apples,
    limes/lemons, dairy carton bands) and reflection-padded rotation to avoid
    black corner artifacts.
    """
    framing: Callable[[Image.Image], Image.Image]
    if crop_mode == "fit":
        framing = FitToSquare(img_size)
    elif crop_mode == "random":
        framing = transforms.RandomResizedCrop(
            img_size,
            scale=(0.65, 1.0),
            ratio=(0.75, 1.33),
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
    else:
        raise ValueError(f"Unsupported training crop mode {crop_mode!r}. Choose from {TRAIN_CROP_MODES}.")

    return transforms.Compose(
        [
            framing,
            transforms.RandomHorizontalFlip(p=0.5),
            ReflectRandomRotation(degrees=15.0, p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3), value="random"),
        ]
    )


def build_eval_transforms(
    img_size: int = 288,
    crop_mode: str = "squash",
    crop_pct: float = 0.875,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Deterministic validation/test transforms."""
    if crop_mode == "squash":
        resize_ops: list[Any] = [
            transforms.Resize(
                (img_size, img_size),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            )
        ]
    elif crop_mode == "center":
        resize_size = int(round(img_size / crop_pct))
        resize_ops = [
            transforms.Resize(
                resize_size,
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            transforms.CenterCrop(img_size),
        ]
    elif crop_mode == "fit":
        resize_ops = [FitToSquare(img_size)]
    else:
        raise ValueError(f"Unsupported evaluation crop mode {crop_mode!r}. Choose from {EVAL_CROP_MODES}.")

    return transforms.Compose(
        [
            *resize_ops,
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class GroceryCSVDataset(Dataset):
    """Loads GroceryMerged images (mixed .jpg and .png) from a split CSV."""

    def __init__(
        self,
        data_dir: str | Path,
        csv_path: str | Path,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        only_originals: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.csv_path = Path(csv_path)
        self.transform = transform

        with open(self.csv_path, newline="", encoding="utf-8") as f:
            raw_rows = list(csv.DictReader(f))

        if only_originals:
            self.rows = [r for r in raw_rows if r.get("is_aug", "0") == "0"]
        else:
            self.rows = raw_rows

        self.labels = [int(r["label_id"]) for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        img_path = self.data_dir / row["rel_path"]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = TF.to_tensor(img)
        return tensor, int(row["label_id"])


def build_sqrt_sampler(
    labels: list[int],
    power: float = 0.5,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Square-root class-balanced sampler (w_i = n_c ** (-power)).

    With power=0.5, compresses a 10.4x imbalance (25 vs 260) down to ~3.2x,
    lifting tail-class recall without heavy overfitting on rare classes.
    """
    counts = Counter(labels)
    weights = torch.tensor(
        [counts[y] ** (-power) for y in labels],
        dtype=torch.double,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(labels),
        replacement=True,
        generator=generator,
    )


def load_classes_metadata(classes_csv: str | Path) -> dict[int, dict[str, str]]:
    """Return mapping label_id -> metadata dict from classes.csv."""
    with open(classes_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {int(r["label_id"]): r for r in rows}


class BackgroundPrefetchLoader:
    """In-process single-thread prefetcher to overlap CPU PIL transforms with GPU compute.

    Avoids Windows multiprocessing spawn / ROCm DLL duplication while keeping
    1-2 CPU batches ready in RAM.
    """

    def __init__(self, loader: Any, prefetch: int = 2) -> None:
        self.loader = loader
        self.prefetch = max(1, int(prefetch))
        self.batch_size = getattr(loader, "batch_size", None)

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator[Any]:
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch)
        sentinel = object()
        stop_event = threading.Event()

        def _producer() -> None:
            try:
                for batch in self.loader:
                    if stop_event.is_set():
                        break
                    q.put(batch)
            except Exception as exc:
                q.put(exc)
            finally:
                q.put(sentinel)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()
        try:
            while True:
                item = q.get()
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_event.set()
            # Drain queue briefly so producer exits cleanly on early break
            while thread.is_alive():
                try:
                    q.get_nowait()
                except queue.Empty:
                    thread.join(timeout=0.05)

