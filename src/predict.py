"""Single-image inference wrapper and CLI for trained GroceryMerged SE-ResNeXt50 models."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import src  # noqa: F401 - sets ROCm stability env defaults before torch import
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.clean_dataset import detect_symmetric_gray_letterbox
from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_eval_transforms,
    load_classes_metadata,
)
from src.model import DEFAULT_MODEL_NAME, create_seresnext50

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PredictionItem:
    rank: int
    label_id: int
    label: str
    source: str
    coarse: str
    probability: float


@dataclass
class PredictionResult:
    predictions: list[PredictionItem]
    elapsed_ms: float
    was_deletterboxed: bool
    orig_size: tuple[int, int]
    processed_size: tuple[int, int]
    processed_image: Image.Image
    tta: bool
    device_name: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_ms": round(self.elapsed_ms, 1),
            "was_deletterboxed": self.was_deletterboxed,
            "orig_size": list(self.orig_size),
            "processed_size": list(self.processed_size),
            "tta": self.tta,
            "device": self.device_name,
            "predictions": [
                {
                    "rank": p.rank,
                    "label_id": p.label_id,
                    "label": p.label,
                    "source": p.source,
                    "coarse": p.coarse,
                    "probability": round(p.probability, 6),
                }
                for p in self.predictions
            ],
        }


def _resolve_classes_csv(ckpt_cfg: dict[str, Any], classes_csv: Path | None = None) -> Path:
    if classes_csv is not None and classes_csv.exists():
        return classes_csv
    cfg_path = ckpt_cfg.get("classes_csv")
    if cfg_path:
        p = Path(cfg_path)
        if p.exists():
            return p
        p_rel = ROOT / cfg_path
        if p_rel.exists():
            return p_rel
    for candidate in (ROOT / "data_clean" / "classes.csv", ROOT / "classes.csv"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate classes.csv for checkpoint.")


class GroceryPredictor:
    """Loads a trained SE-ResNeXt50 checkpoint and runs single-image inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cpu",
        classes_csv: str | Path | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.device_name = (
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        )

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.config: dict[str, Any] = ckpt.get("config", {})
        self.best_epoch = ckpt.get("epoch")
        self.best_source = ckpt.get("best_source", "unknown")
        self.best_val_macro_f1 = ckpt.get("best_val_macro_f1")

        self.model_name = self.config.get("model", DEFAULT_MODEL_NAME)
        self.num_classes = int(self.config.get("num_classes", 104))
        self.eval_img_size = int(self.config.get("eval_img_size", 288))
        self.eval_crop_mode = self.config.get("eval_crop_mode", "squash")
        mean = tuple(self.config.get("norm_mean", IMAGENET_MEAN))
        std = tuple(self.config.get("norm_std", IMAGENET_STD))

        resolved_classes = _resolve_classes_csv(
            self.config, Path(classes_csv) if classes_csv is not None else None
        )
        self.classes_meta = load_classes_metadata(resolved_classes)
        self.transform = build_eval_transforms(
            img_size=self.eval_img_size,
            crop_mode=self.eval_crop_mode,
            mean=mean,
            std=std,
        )

        self.model = create_seresnext50(
            model_name=self.model_name,
            num_classes=self.num_classes,
            pretrained=False,
            drop_rate=0.0,
            drop_path_rate=0.0,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image | str | Path,
        topk: int = 5,
        tta: bool = True,
        auto_deletterbox: bool = True,
    ) -> PredictionResult:
        if isinstance(image, (str, Path)):
            with Image.open(image) as raw:
                pil_img = ImageOps.exif_transpose(raw).convert("RGB")
        else:
            pil_img = ImageOps.exif_transpose(image).convert("RGB")

        orig_size = pil_img.size
        was_deletterboxed = False
        if auto_deletterbox:
            arr = np.asarray(pil_img)
            box, was_cropped = detect_symmetric_gray_letterbox(arr)
            if was_cropped:
                pil_img = pil_img.crop(box)
                was_deletterboxed = True

        processed_size = pil_img.size
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else nullcontext()
        )
        with amp_ctx:
            logits = self.model(tensor)
            probs = F.softmax(logits.float(), dim=1)
            if tta:
                logits_flip = self.model(torch.flip(tensor, dims=[-1]))
                probs = 0.5 * (probs + F.softmax(logits_flip.float(), dim=1))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        k = min(max(1, topk), self.num_classes)
        top_probs, top_ids = torch.topk(probs[0], k=k)

        items: list[PredictionItem] = []
        for rank, (prob, cid) in enumerate(zip(top_probs.tolist(), top_ids.tolist()), start=1):
            meta = self.classes_meta.get(
                cid, {"label": str(cid), "source": "unknown", "coarse": "unknown"}
            )
            items.append(
                PredictionItem(
                    rank=rank,
                    label_id=cid,
                    label=meta["label"],
                    source=meta.get("source", "unknown"),
                    coarse=meta.get("coarse", "unknown"),
                    probability=float(prob),
                )
            )

        return PredictionResult(
            predictions=items,
            elapsed_ms=elapsed_ms,
            was_deletterboxed=was_deletterboxed,
            orig_size=orig_size,
            processed_size=processed_size,
            processed_image=pil_img,
            tta=tta,
            device_name=self.device_name,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Classify a single grocery image with SE-ResNeXt50.")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs" / "seresnext50_clean_primary" / "best.pt",
    )
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--no-tta", dest="tta", action="store_false")
    p.set_defaults(tta=True)
    p.add_argument("--no-deletterbox", dest="deletterbox", action="store_false")
    p.set_defaults(deletterbox=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    predictor = GroceryPredictor(args.checkpoint, device=args.device)
    res = predictor.predict(
        args.image,
        topk=args.topk,
        tta=args.tta,
        auto_deletterbox=args.deletterbox,
    )
    print(json.dumps(res.to_dict(), indent=2))


if __name__ == "__main__":
    main()
