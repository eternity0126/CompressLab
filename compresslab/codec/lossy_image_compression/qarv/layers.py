"""Official QARV building blocks (IEEE TPAMI 2024), ported to pure PyTorch without timm.

Reference:
    https://github.com/duanzhiihao/lossy-vae/tree/main/lvae/models

All module names, parameter names, and tensor shapes are kept 100% identical to the official
``duanzhiihao/lossy-vae`` ``qarv_base`` model so official checkpoints (e.g. ``qarv_base-2022-dec-12.pt``)
load with ``strict=True``.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Optional

import scipy.stats
import torch
import torch.distributions as td
import torch.nn as nn
import torch.nn.functional as tnf
from torch import Tensor

from compresslab.core.entropy_models import GaussianConditional
from compresslab.core.ops import LowerBound


def get_conv(in_ch: int, out_ch: int, kernel_size: int, stride: int, padding: int, zero_bias: bool = True, zero_weights: bool = False) -> nn.Conv2d:
    conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding)
    if zero_bias:
        conv.bias.data.mul_(0.0)
    if zero_weights:
        conv.weight.data.mul_(0.0)
    return conv


def conv_k1s1(in_ch: int, out_ch: int, zero_bias: bool = True, zero_weights: bool = False) -> nn.Conv2d:
    return get_conv(in_ch, out_ch, 1, 1, 0, zero_bias, zero_weights)


def conv_k3s1(in_ch: int, out_ch: int, zero_bias: bool = True, zero_weights: bool = False) -> nn.Conv2d:
    return get_conv(in_ch, out_ch, 3, 1, 1, zero_bias, zero_weights)


def patch_downsample(in_ch: int, out_ch: int, rate: int = 2) -> nn.Conv2d:
    return get_conv(in_ch, out_ch, kernel_size=rate, stride=rate, padding=0)


def patch_upsample(in_ch: int, out_ch: int, rate: int = 2) -> nn.Sequential:
    return nn.Sequential(
        get_conv(in_ch, out_ch * (rate ** 2), kernel_size=1, stride=1, padding=0),
        nn.PixelShuffle(rate),
    )


class SetKey(nn.Module):
    """Dummy layer marking where to tap multi-scale encoder features."""

    def __init__(self, key: str):
        super().__init__()
        self.key = key

    def forward(self, x: Tensor) -> Tensor:
        return x


class CompresionStopFlag(nn.Module):
    """Dummy layer marking where compression can stop without executing synthesis tail."""

    def forward(self, x: Tensor) -> Tensor:
        return x


class FeatureExtractorWithEmbedding(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.enc_blocks = nn.ModuleList(blocks)

    def forward(self, x: Tensor, emb: Optional[Tensor] = None):
        features = OrderedDict()
        for block in self.enc_blocks:
            if isinstance(block, SetKey):
                features[block.key] = x
            elif getattr(block, "requires_embedding", False):
                x = block(x, emb)
            else:
                x = block(x)
        return x, features


def sinusoidal_embedding(values: Tensor, dim: int = 256, max_period: int = 64) -> Tensor:
    assert values.dim() == 1 and (dim % 2) == 0
    exponents = torch.linspace(0, 1, steps=(dim // 2))
    freqs = torch.pow(max_period, -1.0 * exponents).to(device=values.device)
    args = values.view(-1, 1) * freqs.view(1, dim // 2)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class _Mlp(nn.Module):
    """Pure-PyTorch equivalent of ``timm.layers.mlp.Mlp`` with identical ``fc1``/``fc2`` parameter names."""

    def __init__(self, in_features: int, hidden_features: Optional[int] = None, out_features: Optional[int] = None, act_layer=nn.GELU, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class ConvNeXtBlockAdaLN(nn.Module):
    """ConvNeXt block with Adaptive LayerNorm conditioned on lambda embedding."""

    default_embedding_dim = 256

    def __init__(
        self,
        dim: int,
        embed_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
        kernel_size: int = 7,
        mlp_ratio: float = 2,
        residual: bool = True,
        ls_init_value: float = 1e-6,
    ):
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.norm.affine = False

        embed_dim = embed_dim or self.default_embedding_dim
        self.embedding_layer = nn.Sequential(
            nn.GELU(),
            nn.Linear(embed_dim, 2 * dim),
            nn.Unflatten(1, unflattened_size=(1, 1, 2 * dim)),
        )

        hidden = int(mlp_ratio * dim)
        out_dim = out_dim or dim
        self.mlp = _Mlp(dim, hidden_features=hidden, out_features=out_dim, act_layer=nn.GELU)

        if ls_init_value >= 0:
            self.gamma = nn.Parameter(torch.full(size=(1, out_dim, 1, 1), fill_value=1e-6))
        else:
            self.gamma = None

        self.residual = residual
        self.requires_embedding = True

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        shortcut = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.norm(x)
        embedding = self.embedding_layer(emb)
        shift, scale = torch.chunk(embedding, chunks=2, dim=-1)
        x = x * (1 + scale) + shift
        x = self.mlp(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        if self.gamma is not None:
            x = x.mul(self.gamma)
        if self.residual:
            x = x + shortcut
        return x


def _safe_log_prob_mass(distribution, x: Tensor, bin_size: float, prob_clamp: float) -> Tensor:
    prob_mass = distribution.cdf(x + 0.5 * bin_size) - distribution.cdf(x - 0.5 * bin_size)
    return torch.where(
        prob_mass > prob_clamp,
        torch.log(prob_mass.clamp(min=1e-8)),
        distribution.log_prob(x) + math.log(bin_size),
    )


def gaussian_log_prob_mass(mean: Tensor, scale: Tensor, x: Tensor, bin_size: float = 1.0, prob_clamp: float = 1e-6) -> Tensor:
    mean = mean.float()
    scale = scale.float()
    x = x.float()
    return _safe_log_prob_mass(td.Normal(mean, scale), x, bin_size, prob_clamp)


class DiscretizedGaussian(GaussianConditional):
    """Official QARV DiscretizedGaussian (persistent=False scale_table, LowerBound)."""

    def __init__(self, scale_table: Optional[Tensor] = None):
        super(GaussianConditional, self).__init__()
        if scale_table is None:
            scale_table = self._get_default_scale_table()
        self.register_buffer("scale_table", scale_table, persistent=False)
        self.tail_mass = float(1e-9)
        self.lower_bound_scale = LowerBound(scale_table[0])
        self.standard_gaussian = td.Normal(loc=0, scale=1)

    @staticmethod
    def _get_default_scale_table() -> Tensor:
        return torch.exp(torch.linspace(math.log(0.11), math.log(20.0), steps=64))

    @staticmethod
    def _standardized_quantile(quantile):
        return scipy.stats.norm.ppf(quantile)

    def _standardized_cumulative(self, inputs: Tensor) -> Tensor:
        return self.standard_gaussian.cdf(inputs)


class VRLVBlockBase(nn.Module):
    """Variable-Rate Latent Variable Block (official QARV)."""

    default_embedding_dim = 256

    def __init__(
        self,
        width: int,
        zdim: int,
        enc_key: str,
        enc_width: int,
        embed_dim: Optional[int] = None,
        kernel_size: int = 7,
        mlp_ratio: float = 2,
    ):
        super().__init__()
        self.in_channels = width
        self.out_channels = width
        self.enc_key = enc_key

        embed_dim = embed_dim or self.default_embedding_dim
        self.resnet_front = ConvNeXtBlockAdaLN(width, embed_dim, kernel_size=kernel_size, mlp_ratio=mlp_ratio)
        self.resnet_end = ConvNeXtBlockAdaLN(width, embed_dim, kernel_size=kernel_size, mlp_ratio=mlp_ratio)
        self.posterior0 = ConvNeXtBlockAdaLN(enc_width, embed_dim, kernel_size=kernel_size)
        self.posterior1 = ConvNeXtBlockAdaLN(width, embed_dim, kernel_size=kernel_size)
        self.posterior2 = ConvNeXtBlockAdaLN(width, embed_dim, kernel_size=kernel_size)
        self.post_merge = conv_k1s1(width + enc_width, width)
        self.posterior = conv_k3s1(width, zdim)
        self.z_proj = conv_k1s1(zdim, width)
        self.prior = conv_k1s1(width, zdim * 2)

        self.discrete_gaussian = DiscretizedGaussian()
        self.is_latent_block = True

    def transform_prior(self, feature: Tensor, lmb_embedding: Tensor):
        feature = self.resnet_front(feature, lmb_embedding)
        pm, plogv = self.prior(feature).chunk(2, dim=1)
        plogv = tnf.softplus(plogv + 2.3) - 2.3
        pv = torch.exp(plogv)
        return feature, pm, pv

    def transform_posterior(self, feature: Tensor, enc_feature: Tensor, lmb_embedding: Tensor) -> Tensor:
        enc_feature = self.posterior0(enc_feature, lmb_embedding)
        feature = self.posterior1(feature, lmb_embedding)
        merged = self.post_merge(torch.cat([feature, enc_feature], dim=1))
        merged = self.posterior2(merged, lmb_embedding)
        return self.posterior(merged)

    def fuse_feature_and_z(self, feature: Tensor, z: Tensor) -> Tensor:
        return feature + self.z_proj(z)

    def forward(
        self,
        feature: Tensor,
        lmb_embedding: Tensor,
        enc_feature: Optional[Tensor] = None,
        mode: str = "trainval",
        strings=None,
    ):
        feature, pm, pv = self.transform_prior(feature, lmb_embedding)
        additional = {}

        if mode == "trainval":
            qm = self.transform_posterior(feature, enc_feature, lmb_embedding)
            if self.training:
                z_noisy = qm + torch.empty_like(qm).uniform_(-0.5, 0.5)
                log_prob = gaussian_log_prob_mass(pm, pv, x=z_noisy, bin_size=1.0, prob_clamp=1e-6)
                kl = -1.0 * log_prob
                z = (torch.round(qm - pm) - (qm - pm)).detach() + qm
            else:
                z, probs = self.discrete_gaussian(qm, scales=pv, means=pm)
                kl = -1.0 * torch.log(probs.clamp(min=1e-9))
            additional["kl"] = kl
        elif mode == "compress":
            qm = self.transform_posterior(feature, enc_feature, lmb_embedding)
            indexes = self.discrete_gaussian.build_indexes(pv)
            out_strings = self.discrete_gaussian.compress(qm, indexes, means=pm)
            z = self.discrete_gaussian.quantize(qm, mode="dequantize", means=pm)
            additional["strings"] = out_strings
        elif mode == "decompress":
            assert strings is not None
            indexes = self.discrete_gaussian.build_indexes(pv)
            z = self.discrete_gaussian.decompress(strings, indexes, means=pm)
        else:
            raise ValueError(f"Unknown mode={mode}")

        feature = self.fuse_feature_and_z(feature, z)
        feature = self.resnet_end(feature, lmb_embedding)
        return feature, additional

    def update(self, force: bool = False) -> bool:
        return self.discrete_gaussian.update(force=force)
