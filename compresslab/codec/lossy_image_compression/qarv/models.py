"""QARV

Paper: QARV: Quantization-Aware ResNet VAE for Lossy Image Compression (IEEE TPAMI 2023)
Paper URL: https://arxiv.org/abs/2302.08899
GitHub: https://github.com/duanzhiihao/lossy-vae
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from compresslab.core.models import CompressionModel, update_registered_buffers

from .layers import (
    CompresionStopFlag,
    ConvNeXtBlockAdaLN,
    DiscretizedGaussian,
    FeatureExtractorWithEmbedding,
    SetKey,
    VRLVBlockBase,
    patch_downsample,
    patch_upsample,
    sinusoidal_embedding,
)


class QARV(CompressionModel):
    """QARV: Quantization-Aware ResNet VAE (IEEE TPAMI 2023).

    Supports variable-rate inference by sweeping ``lmb`` (e.g.
    ``16, 32, 64, 128, 256, 512, 1024, 2048``).
    """

    downsampling_factor: int = 64
    MAX_LMB: float = 8192.0

    def __init__(
        self,
        lmb: float = 256.0,
        lmb_range: Sequence[float] = (16.0, 2048.0),
        ch: int = 128,
        enc_dims: Optional[Sequence[int]] = None,
        dec_dims: Optional[Sequence[int]] = None,
        z_dims: Sequence[int] = (32, 32, 96, 8),
        enc_depths: Sequence[int] = (6, 6, 6, 4, 4),
        latent_depths: Sequence[int] = (1, 2, 3, 3),
        dec_tail_depth: int = 8,
        lmb_embed_dim: Sequence[int] = (256, 256),
        sin_period: int = 64,
        im_shift: float = -0.4546259594901961,
        im_scale: float = 3.67572653978347,
        **kwargs,
    ):
        super().__init__()
        self.lmb = float(lmb)
        self.lmb_range = (float(lmb_range[0]), float(lmb_range[1]))
        self.default_lmb = self.lmb
        self.lmb_embed_dim = (int(lmb_embed_dim[0]), int(lmb_embed_dim[1]))
        self._sin_period = int(sin_period)
        self.im_shift = float(im_shift)
        self.im_scale = float(im_scale)
        self.max_stride = 64

        embed_dim = self.lmb_embed_dim[1]
        enc_dims = list(enc_dims) if enc_dims is not None else [192, ch * 3, ch * 4, ch * 4, ch * 4]
        dec_dims = list(dec_dims) if dec_dims is not None else [ch * 4, ch * 4, ch * 3, ch * 2, ch * 1]
        z_dims = list(z_dims)
        enc_depths = list(enc_depths)
        latent_depths = list(latent_depths)

        im_channels = 3
        enc_blocks = [
            patch_downsample(im_channels, enc_dims[0], rate=4),
            *[ConvNeXtBlockAdaLN(enc_dims[0], embed_dim=embed_dim, kernel_size=7) for _ in range(enc_depths[0])],
            ConvNeXtBlockAdaLN(enc_dims[0], embed_dim=embed_dim),
            patch_downsample(enc_dims[0], enc_dims[1]),
            *[ConvNeXtBlockAdaLN(enc_dims[1], embed_dim=embed_dim, kernel_size=7) for _ in range(enc_depths[1])],
            SetKey("enc_s8"),
            ConvNeXtBlockAdaLN(enc_dims[1], embed_dim=embed_dim),
            patch_downsample(enc_dims[1], enc_dims[2]),
            *[ConvNeXtBlockAdaLN(enc_dims[2], embed_dim=embed_dim, kernel_size=5) for _ in range(enc_depths[2])],
            SetKey("enc_s16"),
            ConvNeXtBlockAdaLN(enc_dims[2], embed_dim=embed_dim),
            patch_downsample(enc_dims[2], enc_dims[3]),
            *[ConvNeXtBlockAdaLN(enc_dims[3], embed_dim=embed_dim, kernel_size=3) for _ in range(enc_depths[3])],
            SetKey("enc_s32"),
            ConvNeXtBlockAdaLN(enc_dims[3], embed_dim=embed_dim),
            patch_downsample(enc_dims[3], enc_dims[4]),
            *[ConvNeXtBlockAdaLN(enc_dims[4], embed_dim=embed_dim, kernel_size=1) for _ in range(enc_depths[4])],
            SetKey("enc_s64"),
        ]

        dec_blocks = [
            *[
                VRLVBlockBase(
                    dec_dims[0], z_dims[0], enc_key="enc_s64", enc_width=enc_dims[-1], embed_dim=embed_dim, kernel_size=1, mlp_ratio=4
                )
                for _ in range(latent_depths[0])
            ],
            ConvNeXtBlockAdaLN(dec_dims[0], embed_dim=embed_dim, kernel_size=1, mlp_ratio=4),
            patch_upsample(dec_dims[0], dec_dims[1], rate=2),
            ConvNeXtBlockAdaLN(dec_dims[1], embed_dim=embed_dim, kernel_size=3, mlp_ratio=3),
            *[
                VRLVBlockBase(
                    dec_dims[1], z_dims[1], enc_key="enc_s32", enc_width=enc_dims[-2], embed_dim=embed_dim, kernel_size=3, mlp_ratio=3
                )
                for _ in range(latent_depths[1])
            ],
            ConvNeXtBlockAdaLN(dec_dims[1], embed_dim=embed_dim, kernel_size=3, mlp_ratio=3),
            patch_upsample(dec_dims[1], dec_dims[2], rate=2),
            ConvNeXtBlockAdaLN(dec_dims[2], embed_dim=embed_dim, kernel_size=5, mlp_ratio=2),
            *[
                VRLVBlockBase(
                    dec_dims[2], z_dims[2], enc_key="enc_s16", enc_width=enc_dims[-3], embed_dim=embed_dim, kernel_size=5, mlp_ratio=2
                )
                for _ in range(latent_depths[2])
            ],
            ConvNeXtBlockAdaLN(dec_dims[2], embed_dim=embed_dim, kernel_size=5, mlp_ratio=2),
            patch_upsample(dec_dims[2], dec_dims[3], rate=2),
            ConvNeXtBlockAdaLN(dec_dims[3], embed_dim=embed_dim, kernel_size=7, mlp_ratio=1.75),
            *[
                VRLVBlockBase(
                    dec_dims[3], z_dims[3], enc_key="enc_s8", enc_width=enc_dims[-4], embed_dim=embed_dim, kernel_size=7, mlp_ratio=1.75
                )
                for _ in range(latent_depths[3])
            ],
            CompresionStopFlag(),
            ConvNeXtBlockAdaLN(dec_dims[3], embed_dim=embed_dim, kernel_size=7, mlp_ratio=1.75),
            patch_upsample(dec_dims[3], dec_dims[4], rate=2),
            *[
                ConvNeXtBlockAdaLN(dec_dims[4], embed_dim=embed_dim, kernel_size=7, mlp_ratio=1.5)
                for _ in range(dec_tail_depth)
            ],
            patch_upsample(dec_dims[4], im_channels, rate=4),
        ]

        self.encoder = FeatureExtractorWithEmbedding(enc_blocks)
        self.dec_blocks = nn.ModuleList(dec_blocks)
        self.bias = nn.Parameter(torch.zeros(1, dec_dims[0], 1, 1))
        self.num_latents = sum(1 for b in self.dec_blocks if getattr(b, "is_latent_block", False))

        self.lmb_embedding = nn.Sequential(
            nn.Linear(self.lmb_embed_dim[0], self.lmb_embed_dim[1]),
            nn.GELU(),
            nn.Linear(self.lmb_embed_dim[1], self.lmb_embed_dim[1]),
        )
        self.register_buffer("_dummy", torch.zeros(1), persistent=False)

    def _get_lmb_embedding(self, lmb: float, n: int, device: torch.device) -> Tensor:
        lmb_tensor = torch.full((n,), float(lmb), device=device)
        scaled = torch.log(lmb_tensor) * self._sin_period / math.log(self.MAX_LMB)
        emb = sinusoidal_embedding(scaled, dim=self.lmb_embed_dim[0], max_period=self._sin_period)
        return self.lmb_embedding(emb)

    def preprocess_input(self, im: Tensor) -> Tensor:
        return (im + self.im_shift) * self.im_scale

    def update(self, scale_table: Optional[Tensor] = None, force: bool = False, update_quantiles: bool = False) -> bool:
        updated = False
        for block in self.dec_blocks:
            if getattr(block, "is_latent_block", False):
                updated |= block.update(force=force)
        return updated

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        for name, module in self.named_modules():
            if isinstance(module, DiscretizedGaussian):
                prefix = f"{name}."
                if any(k.startswith(prefix) for k in state_dict):
                    update_registered_buffers(
                        module,
                        name,
                        ["_quantized_cdf", "_offset", "_cdf_length"],
                        state_dict,
                        policy="resize",
                    )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, x: Tensor, lmb: Optional[float] = None) -> Dict[str, Any]:
        target_lmb = self.lmb if lmb is None else float(lmb)
        x_in = self.preprocess_input(x)
        emb = self._get_lmb_embedding(target_lmb, n=x.shape[0], device=x.device)

        _, enc_features = self.encoder(x_in, emb)
        b, _, h, w = x_in.shape
        feature = self.bias.expand(b, -1, h // self.max_stride, w // self.max_stride)

        likelihoods: Dict[str, Tensor] = {}
        latent_idx = 0
        for block in self.dec_blocks:
            if getattr(block, "is_latent_block", False):
                f_enc = enc_features[block.enc_key]
                feature, stats = block(feature, emb, enc_feature=f_enc, mode="trainval")
                # Convert KL (nats = -log p) to probability mass p for standard CompressLab LossBpp/MetricsEvaluator
                likelihoods[f"z{latent_idx}"] = torch.exp(-stats["kl"]).clamp(min=1e-9)
                latent_idx += 1
            elif getattr(block, "requires_embedding", False):
                feature = block(feature, emb)
            else:
                feature = block(feature)

        # Official QARV outputs in [-1, 1]; map linearly to [0, 1] preserving gradients
        x_hat = feature * 0.5 + 0.5
        return {"x_hat": x_hat, "likelihoods": likelihoods}

    def compress(self, x: Tensor, lmb: Optional[float] = None) -> Dict[str, Any]:
        target_lmb = self.lmb if lmb is None else float(lmb)
        x_in = self.preprocess_input(x)
        emb = self._get_lmb_embedding(target_lmb, n=x.shape[0], device=x.device)

        _, enc_features = self.encoder(x_in, emb)
        b, _, h, w = x_in.shape
        h64, w64 = h // self.max_stride, w // self.max_stride
        feature = self.bias.expand(b, -1, h64, w64)

        strings_list: List[List[bytes]] = []
        for block in self.dec_blocks:
            if getattr(block, "is_latent_block", False):
                f_enc = enc_features[block.enc_key]
                feature, stats = block(feature, emb, enc_feature=f_enc, mode="compress")
                strings_list.append(stats["strings"])
            elif isinstance(block, CompresionStopFlag):
                break
            elif getattr(block, "requires_embedding", False):
                feature = block(feature, emb)
            else:
                feature = block(feature)

        return {"strings": strings_list, "shape": (h64, w64)}

    def decompress(self, strings: List[List[bytes]], shape: Tuple[int, int], lmb: Optional[float] = None) -> Dict[str, Tensor]:
        if len(strings) != self.num_latents:
            raise ValueError(f"Expected {self.num_latents} latent bitstreams, got {len(strings)}.")

        target_lmb = self.lmb if lmb is None else float(lmb)
        b = len(strings[0])
        h64, w64 = shape
        emb = self._get_lmb_embedding(target_lmb, n=b, device=self.bias.device)
        feature = self.bias.expand(b, -1, h64, w64)

        latent_idx = 0
        for block in self.dec_blocks:
            if getattr(block, "is_latent_block", False):
                feature, _ = block(feature, emb, mode="decompress", strings=strings[latent_idx])
                latent_idx += 1
            elif getattr(block, "requires_embedding", False):
                feature = block(feature, emb)
            else:
                feature = block(feature)

        x_hat = (feature.clamp(-1.0, 1.0) * 0.5 + 0.5)
        return {"x_hat": x_hat}
