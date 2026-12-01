from __future__ import annotations

from typing import Dict, Mapping, Type

import torch.nn as nn

from compresslab.loss.loss import Loss
from compresslab.loss.loss_bpp import LossBpp
from compresslab.loss.loss_l1 import LossL1
from compresslab.loss.loss_lpips import LossLpips
from compresslab.loss.loss_ms_ssim import LossMsSsim
from compresslab.loss.loss_mse import LossMse
from compresslab.utils.config import (
    LossBaseCfg,
    LossBppCfg,
    LossL1Cfg,
    LossLpipsCfg,
    LossMseCfg,
    LossMsSsimCfg,
)

LOSSES: Dict[str, Type[Loss]] = {
    "bpp": LossBpp,
    "mse": LossMse,
    "ms_ssim": LossMsSsim,
    "l1": LossL1,
    "lpips": LossLpips,
}


def register_loss(name: str, loss_cls: Type[Loss]) -> None:
    """Register a custom Loss subclass under ``name`` for YAML-driven instantiation."""
    LOSSES[name] = loss_cls


def get_losses(loss_cfgs: Mapping[str, LossBaseCfg]) -> nn.ModuleList:
    """Instantiate all configured losses into an ``nn.ModuleList``."""
    modules = nn.ModuleList()
    for name, cfg in loss_cfgs.items():
        loss_cls = LOSSES.get(name)
        if loss_cls is None:
            available = ", ".join(sorted(LOSSES.keys()))
            raise ValueError(f"Unknown loss '{name}'. Available losses: [{available}].")
        modules.append(loss_cls(cfg))
    return modules


__all__ = [
    "LOSSES",
    "Loss",
    "LossBpp",
    "LossMse",
    "LossMsSsim",
    "LossL1",
    "LossLpips",
    "LossBaseCfg",
    "LossBppCfg",
    "LossMseCfg",
    "LossMsSsimCfg",
    "LossL1Cfg",
    "LossLpipsCfg",
    "register_loss",
    "get_losses",
]
