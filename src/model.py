"""SE-ResNeXt50 model factory, differential LR groups, and EMA utilities."""

from __future__ import annotations

from typing import Any

import timm
import torch
import torch.nn as nn
from timm.layers.grn import GlobalResponseNorm
from timm.utils import ModelEmaV3


DEFAULT_MODEL_NAME = "seresnext50_32x4d.racm_in1k"


class SafeGlobalResponseNorm(GlobalResponseNorm):
    """FP32-safe GlobalResponseNorm preventing bf16 underflow and 0/0 NaN gradients."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            x_g = torch.sqrt(xf.square().sum(dim=self.spatial_dim, keepdim=True) + 1e-12)
            x_n = x_g / (x_g.mean(dim=self.channel_dim, keepdim=True) + self.eps)
            w = self.weight.float().view(self.wb_shape)
            b = self.bias.float().view(self.wb_shape)
            out = xf + torch.addcmul(b, w, xf * x_n)
        return out.to(orig_dtype)


def _patch_grn_fp32_safe(model: nn.Module) -> None:
    """Upgrade timm GlobalResponseNorm layers in-place to SafeGlobalResponseNorm."""
    for mod in model.modules():
        if type(mod) is GlobalResponseNorm:
            mod.__class__ = SafeGlobalResponseNorm


def create_seresnext50(
    model_name: str = DEFAULT_MODEL_NAME,
    num_classes: int = 104,
    pretrained: bool = True,
    drop_rate: float = 0.2,
    drop_path_rate: float = 0.1,
) -> nn.Module:
    """Create a timm image classification model configured for fine-tuning."""
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
        drop_path_rate=drop_path_rate,
    )
    _patch_grn_fp32_safe(model)
    return model


def resolve_model_norm(model: nn.Module) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Resolve input channel mean and std from a timm model config."""
    cfg = timm.data.resolve_model_data_config(model)
    mean = tuple(float(x) for x in cfg["mean"])
    std = tuple(float(x) for x in cfg["std"])
    return mean, std  # type: ignore[return-value]


def build_param_groups(
    model: nn.Module,
    lr: float = 1.5e-4,
    head_lr_mult: float = 10.0,
    weight_decay: float = 1e-2,
) -> list[dict[str, Any]]:
    """Build differential LR param groups excluding BN and bias from weight decay."""
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
    head_param_ids: set[int] = set()
    if isinstance(classifier, nn.Module):
        head_param_ids = {id(p) for p in classifier.parameters()}

    groups: dict[str, list[nn.Parameter]] = {
        "backbone_decay": [],
        "backbone_no_decay": [],
        "head_decay": [],
        "head_no_decay": [],
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = id(param) in head_param_ids or name.startswith(("fc.", "head.", "classifier."))
        is_no_decay = param.ndim <= 1 or name.endswith(".bias")
        prefix = "head" if is_head else "backbone"
        suffix = "no_decay" if is_no_decay else "decay"
        groups[f"{prefix}_{suffix}"].append(param)

    param_groups: list[dict[str, Any]] = []
    specs = [
        ("backbone_decay", lr, weight_decay),
        ("backbone_no_decay", lr, 0.0),
        ("head_decay", lr * head_lr_mult, weight_decay),
        ("head_no_decay", lr * head_lr_mult, 0.0),
    ]
    for group_name, group_lr, group_wd in specs:
        if groups[group_name]:
            param_groups.append(
                {
                    "name": group_name,
                    "params": groups[group_name],
                    "lr": group_lr,
                    "weight_decay": group_wd,
                }
            )
    return param_groups


def build_ema(
    model: nn.Module,
    decay: float = 0.995,
    device: torch.device | str | None = None,
) -> ModelEmaV3:
    """Create ModelEmaV3 calibrated for ~4k fine-tuning steps."""
    return ModelEmaV3(model, decay=decay, use_warmup=True, device=device)
