from __future__ import annotations

import math
from typing import Any, Dict

import torch
from torch import Tensor

from compresslab.loss.loss import Loss
from compresslab.utils.config import LossBppCfg


class LossBpp(Loss[LossBppCfg]):
    """Rate loss in bits per pixel computed from entropy model likelihoods."""

    name = "bpp"

    def compute_loss(self, prediction: Dict[str, Any], target: Tensor) -> Tensor:
        likelihoods = prediction.get("likelihoods")
        if likelihoods is None:
            raise KeyError("LossBpp requires `prediction['likelihoods']` to be present.")

        n, _, h, w = target.shape
        num_pixels = n * h * w
        return sum(
            torch.log(lik).sum() / (-math.log(2) * num_pixels)
            for lik in likelihoods.values()
        )
