from __future__ import annotations

from typing import Any, Dict

from torch import Tensor

from compresslab.loss.loss import Loss
from compresslab.utils.config import LossMsSsimCfg


class LossMsSsim(Loss[LossMsSsimCfg]):
    """Multi-Scale SSIM distortion loss (``1 - MS-SSIM``)."""

    name = "ms_ssim"

    def __init__(self, cfg: LossMsSsimCfg):
        super().__init__(cfg)
        self._metric_cache: Dict[str, Any] = {}

    def _get_metric(self, device):
        metric = self._metric_cache.get("ms_ssim")
        if metric is None:
            from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure

            metric = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0)
            self._metric_cache["ms_ssim"] = metric
        if next(metric.buffers(), None) is not None:
            buf_device = next(metric.buffers()).device
            if buf_device != device:
                metric = metric.to(device)
                self._metric_cache["ms_ssim"] = metric
        else:
            metric = metric.to(device)
            self._metric_cache["ms_ssim"] = metric
        return metric

    def compute_loss(self, prediction: Dict[str, Any], target: Tensor) -> Tensor:
        x_hat: Tensor = prediction["x_hat"]
        metric = self._get_metric(x_hat.device)
        return 1.0 - metric(x_hat, target)
