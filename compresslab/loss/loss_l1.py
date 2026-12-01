from __future__ import annotations

from typing import Any, Dict

import torch.nn.functional as F
from torch import Tensor

from compresslab.loss.loss import Loss
from compresslab.utils.config import LossL1Cfg


class LossL1(Loss[LossL1Cfg]):
    """L1 / MAE pixel distortion loss."""

    name = "l1"

    def compute_loss(self, prediction: Dict[str, Any], target: Tensor) -> Tensor:
        x_hat: Tensor = prediction["x_hat"]
        return F.l1_loss(x_hat, target)
