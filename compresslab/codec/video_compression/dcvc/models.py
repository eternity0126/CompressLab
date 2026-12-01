"""DCVC-RT & DCVC-UF

Paper:
    - DCVC-RT: Towards Practical Real-Time Neural Video Compression (CVPR 2025, https://arxiv.org/abs/2502.20762)
    - DCVC-UF: Ultra-Fast Neural Video Compression (CVPR 2026, https://arxiv.org/abs/2606.04410)
GitHub: https://github.com/microsoft/DCVC
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from compresslab.core.transforms.functional import rgb2ycbcr, ycbcr2rgb


def _extract_state_dict(ckpt: Any) -> Dict[str, Tensor]:
    if isinstance(ckpt, dict):
        for key in ("state_dict", "net", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    return {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in ckpt.items()
    }


class _BaseDCVCAdapter(nn.Module):
    """Shared adapter wrapping vendored DCVC `DMCI` (I-frame) and `DMC` (P-frame) models."""

    def __init__(
        self,
        qp_i: int = 32,
        qp_p: int = 32,
        i_frame_ckpt_path: Optional[str] = None,
        i_frame_module: str = "",
        i_frame_class: str = "DMCI",
        p_frame_module: str = "",
        p_frame_class: str = "DMC",
        color_space: str = "ycbcr",
        force_zero_thres: Optional[float] = 0.12,
        freeze_i_frame: bool = True,
    ):
        super().__init__()
        self.qp_i = int(qp_i)
        self.qp_p = int(qp_p)
        self.color_space = color_space.lower()
        self.force_zero_thres = force_zero_thres

        i_cls = getattr(importlib.import_module(i_frame_module), i_frame_class)
        p_cls = getattr(importlib.import_module(p_frame_module), p_frame_class)

        self.i_frame_net = i_cls()
        self.p_frame_net = p_cls()

        if i_frame_ckpt_path is not None:
            self.load_i_frame_ckpt(i_frame_ckpt_path)

        if freeze_i_frame:
            self.i_frame_net.eval()
            for p in self.i_frame_net.parameters():
                p.requires_grad_(False)

    @property
    def downsampling_factor(self) -> int:
        return 16

    def load_i_frame_ckpt(self, ckpt_path: str) -> None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"DCVC I-frame checkpoint not found: {ckpt_path}. "
                "See `cache/pretrained_models/DCVC/README.md`."
            )
        logging.info(f"Loading DCVC I-frame checkpoint from {ckpt_path}")
        sd = _extract_state_dict(torch.load(ckpt_path, map_location="cpu"))
        self.i_frame_net.load_state_dict(sd, strict=False)

    def load_pretrained_ckpt(self, ckpt_path: str) -> None:
        """Called by `VideoCodecTrainer` when `ckpt_path` is provided in config/sweep."""
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"DCVC P-frame checkpoint not found: {ckpt_path}. "
                "See `cache/pretrained_models/DCVC/README.md`."
            )
        logging.info(f"Loading DCVC P-frame checkpoint from {ckpt_path}")
        sd = _extract_state_dict(torch.load(ckpt_path, map_location="cpu"))
        self.p_frame_net.load_state_dict(sd, strict=False)

    def update_for_inference(self) -> None:
        if hasattr(self.i_frame_net, "update"):
            self.i_frame_net.update(self.force_zero_thres)
        if hasattr(self.p_frame_net, "update"):
            self.p_frame_net.update(self.force_zero_thres)

    def _to_codec_space(self, x: Tensor) -> Tensor:
        return rgb2ycbcr(x).clamp(0.0, 1.0) if self.color_space == "ycbcr" else x

    def _from_codec_space(self, x: Tensor) -> Tensor:
        return ycbcr2rgb(x).clamp(0.0, 1.0) if self.color_space == "ycbcr" else x.clamp(0.0, 1.0)

    def _extract_likelihoods(self, out: Dict[str, Any]) -> Dict[str, Tensor]:
        if "likelihoods" in out and isinstance(out["likelihoods"], dict):
            return out["likelihoods"]
        if "bit" in out:
            bit = out["bit"]
            return {"bit": torch.exp(-bit * torch.log(torch.tensor(2.0, device=bit.device)))}
        raise KeyError(
            f"DCVC forward output does not contain 'likelihoods' or 'bit' keys (got {list(out.keys())})."
        )

    def forward(self, frames: Tensor, intra_period: int = -1, **kwargs):
        if frames.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, T, C, H, W), got shape {tuple(frames.shape)}.")
        outputs = []
        ref_state = None
        for t in range(frames.shape[1]):
            x_t = frames[:, t]
            is_intra = (t == 0) or (intra_period > 0 and t % intra_period == 0)
            out_t = self.forward_i_frame(x_t, **kwargs) if is_intra else self.forward_p_frame(x_t, ref_state, **kwargs)
            ref_state = out_t["ref_state"]
            outputs.append(out_t)
        return outputs

    def forward_i_frame(self, x: Tensor, **kwargs) -> Dict[str, Any]:
        x_in = self._to_codec_space(x)
        qp = kwargs.get("qp_i", self.qp_i)
        with torch.set_grad_enabled(any(p.requires_grad for p in self.i_frame_net.parameters())):
            out = self.i_frame_net(x_in, qp)
        x_hat_codec = out["x_hat"]
        if hasattr(self.p_frame_net, "clear_dpb"):
            self.p_frame_net.clear_dpb()
        if hasattr(self.p_frame_net, "add_ref_frame"):
            self.p_frame_net.add_ref_frame(None, x_hat_codec)
        return {
            "x_hat": self._from_codec_space(x_hat_codec),
            "likelihoods": self._extract_likelihoods(out),
            "ref_state": {"x_hat": x_hat_codec, "feature": out.get("feature")},
        }

    def forward_p_frame(self, x: Tensor, ref_state: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        x_in = self._to_codec_space(x)
        qp = kwargs.get("qp_p", self.qp_p)
        out = self.p_frame_net(x_in, qp)
        x_hat_codec = out["x_hat"]
        return {
            "x_hat": self._from_codec_space(x_hat_codec),
            "likelihoods": self._extract_likelihoods(out),
            "ref_state": {"x_hat": x_hat_codec, "feature": out.get("feature")},
        }

    def compress_i_frame(self, x: Tensor, **kwargs) -> Dict[str, Any]:
        x_in = self._to_codec_space(x)
        qp = kwargs.get("qp_i", self.qp_i)
        encoded = self.i_frame_net.compress(x_in, qp)
        bit_stream = encoded["bit_stream"]
        if hasattr(self.p_frame_net, "clear_dpb"):
            self.p_frame_net.clear_dpb()
        return {
            "strings": [bit_stream] if isinstance(bit_stream, (bytes, bytearray)) else bit_stream,
            "raw": encoded,
            "qp": qp,
            "shape": x_in.shape[-2:],
            "ref_state": {},
        }

    def decompress_i_frame(self, bitstream: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        raw = bitstream["raw"]
        qp = bitstream["qp"]
        h, w = bitstream["shape"]
        sps = {"height": h, "width": w, "ec_part": 0, "use_ada_i": 0}
        decoded = self.i_frame_net.decompress(raw["bit_stream"], sps, qp)
        x_hat_codec = decoded["x_hat"]
        if hasattr(self.p_frame_net, "clear_dpb"):
            self.p_frame_net.clear_dpb()
        if hasattr(self.p_frame_net, "add_ref_frame"):
            self.p_frame_net.add_ref_frame(None, x_hat_codec)
        return {
            "x_hat": self._from_codec_space(x_hat_codec),
            "ref_state": {"x_hat": x_hat_codec, "feature": decoded.get("feature")},
        }

    def compress_p_frame(self, x: Tensor, ref_state: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        x_in = self._to_codec_space(x)
        qp = kwargs.get("qp_p", self.qp_p)
        encoded = self.p_frame_net.compress(x_in, qp)
        bit_stream = encoded["bit_stream"]
        return {
            "strings": [bit_stream] if isinstance(bit_stream, (bytes, bytearray)) else bit_stream,
            "raw": encoded,
            "qp": qp,
            "shape": x_in.shape[-2:],
            "ref_state": ref_state,
        }

    def decompress_p_frame(
        self, bitstream: Dict[str, Any], ref_state: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        raw = bitstream["raw"]
        qp = bitstream["qp"]
        h, w = bitstream["shape"]
        sps = {"height": h, "width": w, "ec_part": 0, "use_ada_i": 0}
        decoded = self.p_frame_net.decompress(raw["bit_stream"], sps, qp)
        x_hat_codec = decoded["x_hat"]
        return {
            "x_hat": self._from_codec_space(x_hat_codec),
            "ref_state": {"x_hat": x_hat_codec, "feature": decoded.get("feature")},
        }


class DCVCRT(_BaseDCVCAdapter):
    """DCVC-RT (CVPR 2025): Real-time neural video compression."""

    def __init__(
        self,
        qp_i: int = 32,
        qp_p: int = 32,
        i_frame_ckpt_path: Optional[str] = None,
        color_space: str = "ycbcr",
        force_zero_thres: Optional[float] = 0.12,
        freeze_i_frame: bool = True,
    ):
        super().__init__(
            qp_i=qp_i,
            qp_p=qp_p,
            i_frame_ckpt_path=i_frame_ckpt_path,
            i_frame_module="compresslab.codec.video_compression.dcvc_rt.models.image_model",
            i_frame_class="DMCI",
            p_frame_module="compresslab.codec.video_compression.dcvc_rt.models.video_model",
            p_frame_class="DMC",
            color_space=color_space,
            force_zero_thres=force_zero_thres,
            freeze_i_frame=freeze_i_frame,
        )


class DCVCUF(_BaseDCVCAdapter):
    """DCVC-UF (CVPR 2026): Ultra-Fast neural video compression.

    Args:
        variant: ``"ld"`` (Low-Delay) or ``"ht"`` (High-Throughput chunk-based).
    """

    def __init__(
        self,
        qp_i: int = 32,
        qp_p: int = 32,
        variant: str = "ld",
        chunk_size: int = 4,
        i_frame_ckpt_path: Optional[str] = None,
        color_space: str = "ycbcr",
        force_zero_thres: Optional[float] = 0.12,
        freeze_i_frame: bool = True,
    ):
        if variant not in ("ld", "ht"):
            raise ValueError(f"Unsupported DCVC-UF variant {variant!r}; expected 'ld' or 'ht'.")
        self.variant = variant
        self.chunk_size = int(chunk_size)
        super().__init__(
            qp_i=qp_i,
            qp_p=qp_p,
            i_frame_ckpt_path=i_frame_ckpt_path,
            i_frame_module="compresslab.codec.video_compression.dcvc_uf.models.image_model",
            i_frame_class="DMCI",
            p_frame_module=f"compresslab.codec.video_compression.dcvc_uf.models.video_model_{variant}",
            p_frame_class="DMC",
            color_space=color_space,
            force_zero_thres=force_zero_thres,
            freeze_i_frame=freeze_i_frame,
        )
