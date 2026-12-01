"""Official HPCM building blocks (ICCV 2025), ported to pure PyTorch without einops.

Reference:
    https://github.com/lyq133/LIC-HPCM

All module names, parameter names, and tensor shapes match the official ``HPCM_Base`` model
for direct ``strict=True`` checkpoint loading.
"""

from __future__ import annotations

import math

import scipy.stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from compresslab._CXX import pmf_to_quantized_cdf as _pmf_to_quantized_cdf
from compresslab.core.ops import LowerBound


def conv3x3(in_ch: int, out_ch: int) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)


def conv1x1(in_ch: int, out_ch: int) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1)


def conv2x2_down(in_ch: int, out_ch: int) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2, padding=0)


def deconv2x2_up(in_ch: int, out_ch: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2, output_padding=0, padding=0)


def conv4x4_down(in_ch: int, out_ch: int) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)


def deconv4x4_up(in_ch: int, out_ch: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, output_padding=0, padding=1)


def dwconv3x3(ch: int) -> nn.Conv2d:
    return nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, groups=ch)


class pconv3x3(nn.Module):
    def __init__(self, N: int, N1: int):
        super().__init__()
        self.N = N
        self.N1 = N1
        self.pconv = nn.Conv2d(self.N1, self.N1, 3, 1, 1)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = torch.split(x, [self.N1, self.N - self.N1], dim=1)
        x1 = self.pconv(x1)
        return torch.cat((x1, x2), 1)


class DWConvRB(nn.Module):
    def __init__(self, N: int = 192, mlp_ratio: int = 2, act=nn.LeakyReLU):
        super().__init__()
        middle_ch = N * mlp_ratio
        self.branch = nn.Sequential(
            dwconv3x3(N),
            conv1x1(N, middle_ch),
            act(),
            conv1x1(middle_ch, N),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.branch(x)


class PConvRB(nn.Module):
    def __init__(self, N: int = 192, partial_ratio: int = 4, mlp_ratio: int = 2, act=nn.LeakyReLU):
        super().__init__()
        N1 = N // partial_ratio
        middle_ch = N * mlp_ratio
        self.branch = nn.Sequential(
            pconv3x3(N, N1),
            conv1x1(N, middle_ch),
            act(inplace=True),
            conv1x1(middle_ch, N),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.branch(x)


def _pmf_to_cdf(pmf: Tensor, tail_mass: Tensor, pmf_length: Tensor, max_length: int) -> Tensor:
    cdf = torch.zeros((len(pmf_length), max_length + 2), dtype=torch.int32, device=pmf.device)
    for i, p in enumerate(pmf):
        prob = torch.cat((p[: pmf_length[i]], tail_mass[i]), dim=0)
        _cdf = torch.IntTensor(_pmf_to_quantized_cdf(prob.tolist(), 16))
        cdf[i, : _cdf.size(0)] = _cdf
    return cdf


class _GeneralNormalCDF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, beta: Tensor, y: Tensor) -> Tensor:
        ctx.absy = torch.pow(torch.abs(y), beta)
        ctx.beta = beta
        return (1.0 + torch.sign(y) * torch.special.gammainc(1.0 / beta, ctx.absy)) / 2.0

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        y = ctx.absy
        beta = ctx.beta
        y_grad = torch.exp(-y - torch.special.gammaln(1.0 / beta)) * beta / 2.0
        return None, grad_output * y_grad


class GGM(nn.Module):
    """Generalized Gaussian Model used in HPCM for entropy estimation."""

    def __init__(
        self,
        beta: float = 1.5,
        scale_bound: float = 0.12,
        likelihood_bound: float = 1e-9,
    ):
        super().__init__()
        self.scale_lower_bound = LowerBound(scale_bound)
        self.likelihood_lower_bound = LowerBound(likelihood_bound)
        self.register_buffer("beta", torch.tensor([beta], dtype=torch.float32))

    def _cdf(self, values: Tensor) -> Tensor:
        return _GeneralNormalCDF.apply(self.beta, values)

    def _likelihood(self, inputs: Tensor, scales: Tensor, means: Tensor = None) -> Tensor:
        half = 0.5
        values = inputs - means if means is not None else inputs
        scales = self.scale_lower_bound(scales)
        upper = self._cdf((values + half) / scales)
        lower = self._cdf((values - half) / scales)
        return upper - lower

    def forward(self, inputs: Tensor, scales: Tensor, means: Tensor = None) -> Tensor:
        likelihood = self._likelihood(inputs, scales, means)
        return self.likelihood_lower_bound(likelihood)

    def _standardized_quantile(self, quantile: float):
        return scipy.stats.gennorm.ppf(quantile, self.beta.item())

    def get_quantized_cdf(self, scale_table: Tensor):
        device = scale_table.device
        scale_table = self.scale_lower_bound(scale_table)

        tail_mass = 1e-6
        multiplier = -self._standardized_quantile(tail_mass / 2.0)
        pmf_center = torch.ceil(scale_table * multiplier).int()
        pmf_length = 2 * pmf_center + 1
        max_length = int(torch.max(pmf_length).item())

        samples = torch.arange(max_length, device=device).int() - pmf_center[:, None]
        samples = samples.float()
        samples_scale = scale_table.unsqueeze(1).float()

        upper = self._cdf((samples + 0.5) / samples_scale)
        lower = self._cdf((samples - 0.5) / samples_scale)
        pmf = upper - lower

        tail = lower[:, :1] + (1.0 - upper[:, -1:])
        quantized_cdf = _pmf_to_cdf(pmf, tail, pmf_length, max_length)
        offset = -pmf_center
        cdf_length = pmf_length + 2
        return quantized_cdf, cdf_length, offset


class CrossAttentionCell(nn.Module):
    """Windowed cross-attention cell for progressive context fusion in HPCM (pure PyTorch)."""

    def __init__(self, input_dim: int, hidden_dim: int, window_size: int, kernel_size: int, num_heads: int = 32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        assert hidden_dim % num_heads == 0
        self.head_dim = hidden_dim // num_heads
        self.conv_q = nn.Conv2d(input_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.conv_k = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.conv_v = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.conv_out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size // 2)
        self.window_size = window_size

    def forward(self, x_t: Tensor, h_prev: Tensor) -> Tensor:
        x_t_init = x_t
        b, c, orig_h, orig_w = x_t.size()
        ws = self.window_size
        pad_h = (ws - orig_h % ws) % ws
        pad_w = (ws - orig_w % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x_t = F.pad(x_t, (0, pad_w, 0, pad_h))
            h_prev = F.pad(h_prev, (0, pad_w, 0, pad_h))

        hp, wp = orig_h + pad_h, orig_w + pad_w
        w1, w2 = hp // ws, wp // ws

        x_win = x_t.view(b, c, w1, ws, w2, ws).permute(0, 2, 4, 1, 3, 5).contiguous().view(b * w1 * w2, c, ws, ws)
        h_win = h_prev.view(b, self.hidden_dim, w1, ws, w2, ws).permute(0, 2, 4, 1, 3, 5).contiguous().view(b * w1 * w2, self.hidden_dim, ws, ws)

        nw = b * w1 * w2
        q = self.conv_q(x_win).view(nw, self.num_heads, self.head_dim, ws * ws).permute(0, 1, 3, 2)
        k = self.conv_k(h_win).view(nw, self.num_heads, self.head_dim, ws * ws)
        v = self.conv_v(h_win).view(nw, self.num_heads, self.head_dim, ws * ws).permute(0, 1, 3, 2)

        attn_scores = torch.matmul(q, k) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.permute(0, 1, 3, 2).contiguous().view(nw, self.hidden_dim, ws, ws)
        attn_output = attn_output.view(b, w1, w2, self.hidden_dim, ws, ws).permute(0, 3, 1, 4, 2, 5).contiguous().view(b, self.hidden_dim, hp, wp)

        if pad_h > 0 or pad_w > 0:
            attn_output = attn_output[:, :, :orig_h, :orig_w]

        return attn_output + self.conv_out(x_t_init)


class g_a(nn.Module):
    def __init__(self, M: int = 320, c1: int = 96, c2: int = 192, c3: int = 384):
        super().__init__()
        mlp_ratio = 4
        partial_ratio = 4
        self.branch = nn.Sequential(
            conv4x4_down(3, c1),
            PConvRB(c1, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c1, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            conv2x2_down(c1, c2),
            PConvRB(c2, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c2, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            conv2x2_down(c2, c3),
            PConvRB(c3, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c3, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c3, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c3, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            conv2x2_down(c3, M),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.branch(x)


class g_s(nn.Module):
    def __init__(self, M: int = 320, c1: int = 96, c2: int = 192, c3: int = 384):
        super().__init__()
        mlp_ratio = 4
        partial_ratio = 4
        self.branch = nn.Sequential(
            deconv2x2_up(M, c3),
            PConvRB(c3, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c3, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c3, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c3, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            deconv2x2_up(c3, c2),
            PConvRB(c2, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c2, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            deconv2x2_up(c2, c1),
            PConvRB(c1, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(c1, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            deconv4x4_up(c1, 3),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.branch(x)


class h_a(nn.Module):
    def __init__(self, M: int = 320, N: int = 256):
        super().__init__()
        mlp_ratio = 4
        partial_ratio = 4
        self.branch = nn.Sequential(
            PConvRB(M, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            conv2x2_down(M, N),
            PConvRB(N, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(N, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(N, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            conv2x2_down(N, N),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.branch(x)


class h_s(nn.Module):
    def __init__(self, M: int = 320, N: int = 256):
        super().__init__()
        mlp_ratio = 4
        partial_ratio = 4
        self.branch = nn.Sequential(
            deconv2x2_up(N, N),
            PConvRB(N, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(N, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            PConvRB(N, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
            deconv2x2_up(N, M * 2),
            PConvRB(M * 2, mlp_ratio=mlp_ratio, partial_ratio=partial_ratio),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.branch(x)


class y_spatial_prior_s1_s2(nn.Module):
    def __init__(self, M: int):
        super().__init__()
        self.branch_1 = nn.Sequential(DWConvRB(M * 3), DWConvRB(M * 3))
        self.branch_2 = nn.Sequential(DWConvRB(M * 3), conv1x1(3 * M, 2 * M))

    def forward(self, x: Tensor, quant_step: Tensor) -> Tensor:
        return self.branch_2(self.branch_1(x) * quant_step)


class y_spatial_prior_s3(nn.Module):
    def __init__(self, M: int):
        super().__init__()
        self.branch_1 = nn.Sequential(DWConvRB(M * 3), DWConvRB(M * 3), DWConvRB(M * 3))
        self.branch_2 = nn.Sequential(DWConvRB(M * 3), DWConvRB(M * 3), conv1x1(3 * M, 2 * M))

    def forward(self, x: Tensor, quant_step: Tensor) -> Tensor:
        return self.branch_2(self.branch_1(x) * quant_step)
