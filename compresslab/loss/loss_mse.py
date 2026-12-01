from __future__ import annotations

from typing import Any, Dict

import torch.nn.functional as F
from torch import Tensor

from compresslab.loss.loss import Loss
from compresslab.utils.config import LossMseCfg


class LossMse(Loss[LossMseCfg]):
    """Mean Squared Error distortion loss (optionally scaled by 255^2 per CompressAI convention)."""

    name = "mse"

    def compute_loss(self, prediction: Dict[str, Any], target: Tensor) -> Tensor:
        x_hat: Tensor = prediction["x_hat"]
        mse = F.mse_loss(x_hat, target)
        if self.cfg.scale_255:
            return mse * (255.0 ** 2)
        return mse
