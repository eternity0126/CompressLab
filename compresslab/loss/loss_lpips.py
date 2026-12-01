from __future__ import annotations

from typing import Any, Dict

from torch import Tensor

from compresslab.loss.loss import Loss
from compresslab.utils.config import LossLpipsCfg


class LossLpips(Loss[LossLpipsCfg]):
    """Perceptual LPIPS loss with lazy-loaded backbone (excluded from model checkpoints)."""

    name = "lpips"

    def __init__(self, cfg: LossLpipsCfg):
        super().__init__(cfg)
        # Kept in a plain dict so pretrained AlexNet/VGG weights are never saved into checkpoints.
        self._backbone_cache: Dict[str, Any] = {}

    def _get_lpips(self, device):
        lpips_mod = self._backbone_cache.get("lpips")
        if lpips_mod is None:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

            lpips_mod = LearnedPerceptualImagePatchSimilarity(
                net_type=self.cfg.net,
                normalize=True,
            ).eval()
            for p in lpips_mod.parameters():
                p.requires_grad_(False)
            self._backbone_cache["lpips"] = lpips_mod

        first_param = next(lpips_mod.parameters(), None)
        if first_param is not None and first_param.device != device:
            lpips_mod = lpips_mod.to(device)
            self._backbone_cache["lpips"] = lpips_mod
        return lpips_mod

    def compute_loss(self, prediction: Dict[str, Any], target: Tensor) -> Tensor:
        x_hat: Tensor = prediction["x_hat"].clamp(0.0, 1.0)
        lpips_mod = self._get_lpips(x_hat.device)
        return lpips_mod(x_hat, target.clamp(0.0, 1.0))
