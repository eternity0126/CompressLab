from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Generic, TypeVar

import torch
import torch.nn as nn
from torch import Tensor

T_cfg = TypeVar("T_cfg")


class Loss(nn.Module, ABC, Generic[T_cfg]):
    """Abstract base class for modular, YAML-configurable losses (DepthSplat-style).

    Each concrete subclass pairs with a typed Pydantic config containing at least
    ``weight: float`` and ``apply_after_step: int``.
    """

    name: str = ""

    def __init__(self, cfg: T_cfg):
        super().__init__()
        self.cfg = cfg

    def is_active(self, global_step: int) -> bool:
        """Return False if ``global_step`` has not yet reached ``cfg.apply_after_step``."""
        return global_step >= getattr(self.cfg, "apply_after_step", 0) and getattr(self.cfg, "weight", 1.0) > 0.0

    def forward(
        self,
        prediction: Dict[str, Any],
        target: Tensor,
        global_step: int = 0,
    ) -> Tensor:
        """Compute the weighted loss value (returns zero tensor before ``apply_after_step``)."""
        if not self.is_active(global_step):
            return target.new_zeros(())
        return self.compute_loss(prediction, target) * self.cfg.weight

    @abstractmethod
    def compute_loss(self, prediction: Dict[str, Any], target: Tensor) -> Tensor:
        """Compute the unweighted scalar loss tensor."""
        raise NotImplementedError
