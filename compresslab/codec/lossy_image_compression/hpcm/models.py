"""HPCM

Paper: Learned Image Compression with Hierarchical Progressive Context Modeling (ICCV 2025)
Paper URL: https://arxiv.org/abs/2507.19125
GitHub: https://github.com/lyq133/LIC-HPCM
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from compresslab.ans import BufferedRansEncoder, RansDecoder
from compresslab.core.models import CompressionModel

from .layers import (
    CrossAttentionCell,
    GGM,
    conv1x1,
    g_a,
    g_s,
    h_a,
    h_s,
    y_spatial_prior_s1_s2,
    y_spatial_prior_s3,
)


def _default_scale_table(min_val: float = 0.12, max_val: float = 256.0, levels: int = 64) -> Tensor:
    return torch.exp(torch.linspace(math.log(min_val), math.log(max_val), levels))


class _HPCMBase(CompressionModel):
    """Base class providing HPCM hierarchical masks, GGM entropy estimation, and rANS helpers."""

    def __init__(self, N: int):
        super().__init__()
        self.N = int(N)
        self.means_hyper = nn.Parameter(torch.zeros(1, N, 1, 1))
        self.scales_hyper = nn.Parameter(torch.ones(1, N, 1, 1))

        self.mask_for_two_part: Dict[str, List[Tensor]] = {}
        self.mask_for_four_part: Dict[str, List[Tensor]] = {}
        self.mask_for_eight_part: Dict[str, List[Tensor]] = {}
        self.mask_for_rec_s2: Dict[str, List[Tensor]] = {}

        self.entropy_estimation = GGM()
        self.register_buffer("scale_table", torch.Tensor())
        self.register_buffer("quantized_cdf_z", torch.Tensor())
        self.register_buffer("cdf_length_z", torch.Tensor())
        self.register_buffer("offset_z", torch.Tensor())
        self.register_buffer("quantized_cdf_y", torch.Tensor())
        self.register_buffer("cdf_length_y", torch.Tensor())
        self.register_buffer("offset_y", torch.Tensor())

    def update(self, scale_table: Optional[Tensor] = None, force: bool = False, update_quantiles: bool = False) -> bool:
        if scale_table is None:
            scale_table = _default_scale_table().to(self.scales_hyper.device)
        self.register_buffer("scale_table", scale_table)
        q_cdf_z, cdf_len_z, off_z = self.entropy_estimation.get_quantized_cdf(self.scales_hyper.detach().view(-1))
        self.register_buffer("quantized_cdf_z", q_cdf_z)
        self.register_buffer("cdf_length_z", cdf_len_z)
        self.register_buffer("offset_z", off_z)
        q_cdf_y, cdf_len_y, off_y = self.entropy_estimation.get_quantized_cdf(scale_table)
        self.register_buffer("quantized_cdf_y", q_cdf_y)
        self.register_buffer("cdf_length_y", cdf_len_y)
        self.register_buffer("offset_y", off_y)
        return True

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        for buf_name in (
            "scale_table",
            "quantized_cdf_z",
            "cdf_length_z",
            "offset_z",
            "quantized_cdf_y",
            "cdf_length_y",
            "offset_y",
        ):
            if buf_name in state_dict:
                buf = getattr(self, buf_name)
                buf.resize_(state_dict[buf_name].size())
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @staticmethod
    def build_indexes_z(size) -> Tensor:
        dims = len(size)
        n, c = size[0], size[1]
        view_dims = [1] * dims
        view_dims[1] = -1
        indexes = torch.arange(c, dtype=torch.int32).view(*view_dims)
        return indexes.repeat(n, 1, *size[2:])

    def build_indexes_conditional(self, scales: Tensor) -> Tensor:
        scale_table = self.scale_table[:-1].to(scales.device).view(1, 1, 1, 1, -1)
        return (scales.unsqueeze(-1) > scale_table).sum(-1)

    @staticmethod
    def compress_symbols(symbols: Tensor, indexes: Tensor, quantized_cdf, cdf_length, offset, encoder) -> None:
        encoder.encode_with_indexes(
            symbols.reshape(-1).int().tolist(),
            indexes.reshape(-1).int().tolist(),
            quantized_cdf,
            cdf_length,
            offset,
        )

    @staticmethod
    def decompress_symbols(indexes: Tensor, quantized_cdf, cdf_length, offset, decoder) -> Tensor:
        values = decoder.decode_stream(
            indexes.reshape(-1).int().tolist(),
            quantized_cdf,
            cdf_length,
            offset,
        )
        return torch.tensor(values, device=indexes.device, dtype=torch.float32).reshape(indexes.size())

    @staticmethod
    def ste_round(x: Tensor) -> Tensor:
        return (torch.round(x) - x).detach() + x

    @staticmethod
    def add_noise(x: Tensor) -> Tensor:
        return x + torch.empty_like(x).uniform_(-0.5, 0.5)

    def process_with_mask(self, y: Tensor, scales: Tensor, means: Tensor, mask: Tensor):
        scales_hat = scales * mask
        means_hat = means * mask
        y_res = (y - means_hat) * mask
        y_q = self.ste_round(y_res) if self.training else torch.round(y_res)
        y_hat = y_q + means_hat
        return y_res, y_q, y_hat, scales_hat

    def get_one_channel_two_parts_mask(self, height: int, width: int, dtype, device):
        micro_mask = torch.tensor(((1, 0), (0, 1)), dtype=dtype, device=device)
        mask_0 = micro_mask.repeat(height // 2, width // 2).unsqueeze(0).unsqueeze(0)
        return [mask_0, 1.0 - mask_0]

    def get_mask_two_parts(self, batch: int, channel: int, height: int, width: int, dtype, device):
        key = f"{batch}_{channel}x{width}x{height}"
        with torch.no_grad():
            if key not in self.mask_for_two_part:
                assert channel % 2 == 0
                m = torch.ones((batch, channel // 2, height, width), dtype=dtype, device=device)
                m0, m1 = self.get_one_channel_two_parts_mask(height, width, dtype, device)
                self.mask_for_two_part[key] = [torch.cat((m * m0, m * m1), dim=1), torch.cat((m * m1, m * m0), dim=1)]
        return [m.to(device=device, dtype=dtype) for m in self.mask_for_two_part[key]]

    def get_one_channel_four_parts_mask(self, height: int, width: int, dtype, device):
        patterns = (((1, 0), (0, 0)), ((0, 1), (0, 0)), ((0, 0), (1, 0)), ((0, 0), (0, 1)))
        out = []
        for pat in patterns:
            mm = torch.tensor(pat, dtype=dtype, device=device)
            mask = mm.repeat((height + 1) // 2, (width + 1) // 2)[:height, :width].unsqueeze(0).unsqueeze(0)
            out.append(mask)
        return tuple(out)

    def get_mask_four_parts(self, batch: int, channel: int, height: int, width: int, dtype, device):
        key = f"{batch}_{channel}x{width}x{height}"
        with torch.no_grad():
            if key not in self.mask_for_four_part:
                assert channel % 4 == 0
                m = torch.ones((batch, channel // 4, height, width), dtype=dtype, device=device)
                m0, m1, m2, m3 = self.get_one_channel_four_parts_mask(height, width, dtype, device)
                self.mask_for_four_part[key] = [
                    torch.cat((m * m0, m * m1, m * m2, m * m3), dim=1),
                    torch.cat((m * m3, m * m2, m * m1, m * m0), dim=1),
                    torch.cat((m * m2, m * m3, m * m0, m * m1), dim=1),
                    torch.cat((m * m1, m * m0, m * m3, m * m2), dim=1),
                ]
        return [m.to(device=device, dtype=dtype) for m in self.mask_for_four_part[key]]

    def _build_eight_part_masks(self, patterns, repeat_2x2: bool, height: int, width: int, dtype, device):
        div = 8 if repeat_2x2 else 4
        mask_list = []
        for pat in patterns:
            mm = torch.tensor(pat, dtype=dtype, device=device)
            if repeat_2x2:
                mm = mm.repeat(2, 2)
            mask = mm.repeat((height + div - 1) // div, (width + div - 1) // div)[:height, :width].unsqueeze(0).unsqueeze(0)
            mask_list.append(mask)
        return mask_list

    def get_one_channel_eight_parts_mask(self, height: int, width: int, dtype, device):
        patterns = [
            ((1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0)),
            ((0, 0, 1, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1)),
            ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0), (0, 1, 0, 0)),
            ((0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0)),
            ((0, 0, 0, 1), (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0)),
            ((0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0), (1, 0, 0, 0)),
        ]
        return self._build_eight_part_masks(patterns, True, height, width, dtype, device)

    def get_one_channel_eight_parts_mask_for_s1(self, height: int, width: int, dtype, device):
        patterns = [
            ((1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 1, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
        ]
        return self._build_eight_part_masks(patterns, False, height, width, dtype, device)

    def get_one_channel_eight_parts_mask_for_s2(self, height: int, width: int, dtype, device):
        patterns = [
            ((1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0)),
            ((0, 0, 1, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1)),
            ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0), (0, 1, 0, 0)),
            ((0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0)),
            ((0, 0, 0, 1), (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0)),
            ((0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 0), (1, 0, 0, 0)),
        ]
        return self._build_eight_part_masks(patterns, False, height, width, dtype, device)

    def get_mask_eight_parts(self, batch: int, channel: int, height: int, width: int, dtype, device):
        key = f"{batch}_{channel}x{width}x{height}"
        with torch.no_grad():
            if key not in self.mask_for_eight_part:
                assert channel % 8 == 0
                m = torch.ones((batch, channel // 8, height, width), dtype=dtype, device=device)
                masks_1ch = self.get_one_channel_eight_parts_mask(height, width, dtype, device)
                cat_list = [
                    [0, 2, 4, 6, 1, 3, 5, 7],
                    [1, 3, 5, 7, 0, 2, 4, 6],
                    [2, 4, 6, 0, 3, 5, 7, 1],
                    [3, 5, 7, 1, 2, 4, 6, 0],
                    [4, 6, 0, 2, 5, 7, 1, 3],
                    [5, 7, 1, 3, 4, 6, 0, 2],
                    [6, 0, 2, 4, 7, 1, 3, 5],
                    [7, 1, 3, 5, 6, 0, 2, 4],
                ]
                self.mask_for_eight_part[key] = [
                    torch.cat([m * masks_1ch[cat_list[i][j]] for j in range(8)], dim=1) for i in range(8)
                ]
        return [m.to(device=device, dtype=dtype) for m in self.mask_for_eight_part[key]]

    def get_mask_for_s1(self, batch: int, channel: int, height: int, width: int, dtype, device):
        assert channel % 8 == 0
        m = torch.ones((batch, channel // 8, height, width), dtype=dtype, device=device)
        masks_1ch = self.get_one_channel_eight_parts_mask_for_s1(height, width, dtype, device)
        return [m * masks_1ch[i] for i in (0, 2, 4, 6, 1, 3, 5, 7)]

    def get_mask_for_rec_s2(self, batch: int, channel: int, height: int, width: int, dtype, device):
        key = f"{batch}_{channel}x{width}x{height}"
        with torch.no_grad():
            if key not in self.mask_for_rec_s2:
                assert channel % 4 == 0
                m = torch.ones((batch, channel // 4, height, width), dtype=dtype, device=device)
                m0, m1, m2, m3 = self.get_one_channel_four_parts_mask(height, width, dtype, device)
                self.mask_for_rec_s2[key] = [m * m0, m * m1, m * m2, m * m3]
        return [m.to(device=device, dtype=dtype) for m in self.mask_for_rec_s2[key]]

    def get_mask_for_s2(self, batch: int, channel: int, height: int, width: int, dtype, device):
        assert channel % 8 == 0
        m = torch.ones((batch, channel // 8, height, width), dtype=dtype, device=device)
        masks_1ch = self.get_one_channel_eight_parts_mask_for_s2(height, width, dtype, device)
        idx1 = [0, 2, 4, 6, 1, 3, 5, 7]
        idx2 = [1, 3, 5, 7, 0, 2, 4, 6]
        return [m * masks_1ch[idx1[i]] + m * masks_1ch[idx2[i]] for i in range(8)]

    def get_s2_hyper_with_mask(self, y, mask_list_s1, mask_list_s2, mask_list_rec_s2, batch, channel, height, width, dtype, device):
        recon_y = torch.zeros((batch, channel, height, width), device=device, dtype=dtype)
        mask = torch.cat([mask_list_s2[i] - mask_list_s1[i] for i in range(len(mask_list_s1))], dim=1)
        mask_rec_s2 = torch.cat(mask_list_rec_s2, dim=1)
        recon_y[~(mask_rec_s2.bool())] = y[mask.bool()]
        return recon_y

    def get_s3_hyper_with_mask(self, common_params, mask_list, batch, channel, height, width, dtype, device):
        recon_y = torch.zeros((batch, channel, height, width), device=device, dtype=dtype)
        mask = torch.cat(mask_list, dim=1)
        recon_y[~(mask.bool())] = common_params[~(mask.bool())]
        return recon_y

    def get_s1_s2_with_mask(self, y, mask_list, batch, channel, height, width, reduce):
        sl = channel // reduce
        parts = [
            y[:, sl * i : sl * (i + 1)].masked_select(mask_list[i].bool()).view(batch, sl, height, width)
            for i in range(reduce)
        ]
        return torch.cat(parts, dim=1)

    def recon_for_s2_s3(self, y_curr, mask_list, batch, channel, height, width, dtype, device):
        recon_y = torch.zeros((batch, channel, height, width), device=device, dtype=dtype)
        mask = torch.cat(mask_list, dim=1)
        recon_y[mask.bool()] = y_curr.reshape(-1)
        return recon_y

    @staticmethod
    def combine_for_writing_s1(x: Tensor) -> Tensor:
        return sum(x.chunk(2, 1))

    @staticmethod
    def combine_for_writing_s2(x: Tensor) -> Tensor:
        return sum(x.chunk(4, 1))

    @staticmethod
    def combine_for_writing_s3(x: Tensor) -> Tensor:
        return sum(x.chunk(8, 1))


class HPCM(_HPCMBase):
    """HPCM_Base: Hierarchical Progressive Context Modeling (ICCV 2025)."""

    downsampling_factor: int = 128

    def __init__(
        self,
        M: int = 320,
        N: int = 256,
        c1: int = 96,
        c2: int = 192,
        c3: int = 384,
        num_heads: int = 32,
        **kwargs,
    ):
        super().__init__(N)
        self.g_a = g_a(M=M, c1=c1, c2=c2, c3=c3)
        self.g_s = g_s(M=M, c1=c1, c2=c2, c3=c3)
        self.h_a = h_a(M=M, N=N)
        self.h_s = h_s(M=M, N=N)

        self.y_spatial_prior_adaptor_list_s1 = nn.ModuleList(conv1x1(3 * M, 3 * M) for _ in range(1))
        self.y_spatial_prior_adaptor_list_s2 = nn.ModuleList(conv1x1(3 * M, 3 * M) for _ in range(3))
        self.y_spatial_prior_adaptor_list_s3 = nn.ModuleList(conv1x1(3 * M, 3 * M) for _ in range(6))
        self.y_spatial_prior_s1_s2 = y_spatial_prior_s1_s2(M)
        self.y_spatial_prior_s3 = y_spatial_prior_s3(M)

        self.adaptive_params_list = nn.ParameterList(
            [nn.Parameter(torch.ones((1, M * 3, 1, 1)), requires_grad=True) for _ in range(10)]
        )

        self.attn_s1 = CrossAttentionCell(M * 2, M * 2, window_size=4, kernel_size=1, num_heads=num_heads)
        self.attn_s2 = CrossAttentionCell(M * 2, M * 2, window_size=8, kernel_size=1, num_heads=num_heads)
        self.attn_s3 = CrossAttentionCell(M * 2, M * 2, window_size=8, kernel_size=1, num_heads=num_heads)

        self.context_net = nn.ModuleList(conv1x1(2 * M, 2 * M) for _ in range(2))

    def forward(self, x: Tensor, training: Optional[bool] = None) -> Dict[str, Any]:
        if training is None:
            training = self.training

        y = self.g_a(x)
        z = self.h_a(y)

        if training:
            z_res = z - self.means_hyper
            z_hat = self.ste_round(z_res) + self.means_hyper
            z_likelihoods = self.entropy_estimation(self.add_noise(z_res), self.scales_hyper)
        else:
            z_res_hat = torch.round(z - self.means_hyper)
            z_hat = z_res_hat + self.means_hyper
            z_likelihoods = self.entropy_estimation(z_res_hat, self.scales_hyper)

        params = self.h_s(z_hat)
        y_res, y_q, y_hat, scales_y = self.forward_hpcm(
            y,
            params,
            self.y_spatial_prior_adaptor_list_s1,
            self.y_spatial_prior_s1_s2,
            self.y_spatial_prior_adaptor_list_s2,
            self.y_spatial_prior_s1_s2,
            self.y_spatial_prior_adaptor_list_s3,
            self.y_spatial_prior_s3,
            self.adaptive_params_list,
            self.context_net,
        )

        x_hat = self.g_s(y_hat)

        if training:
            y_likelihoods = self.entropy_estimation(self.add_noise(y_res), scales_y)
        else:
            y_likelihoods = self.entropy_estimation(torch.round(y_res), scales_y)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }

    def forward_hpcm(
        self,
        y,
        common_params,
        y_spatial_prior_adaptor_list_s1,
        y_spatial_prior_s1,
        y_spatial_prior_adaptor_list_s2,
        y_spatial_prior_s2,
        y_spatial_prior_adaptor_list_s3,
        y_spatial_prior_s3,
        adaptive_params_list,
        context_net,
        write: bool = False,
    ):
        B, C, H, W = y.size()
        dtype = common_params.dtype
        device = common_params.device

        # Scale 1 (4x downsample): 2-step coding
        mask_list_s2 = self.get_mask_for_s2(B, C, H, W, dtype, device)
        y_s2 = self.get_s1_s2_with_mask(y, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        mask_list_rec_s2 = self.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)
        y_s1 = self.get_s1_s2_with_mask(y_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)

        scales_all, means_all = common_params.chunk(2, 1)
        scales_s2 = self.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        scales_s1 = self.get_s1_s2_with_mask(scales_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        means_s2 = self.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        means_s1 = self.get_s1_s2_with_mask(means_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        context_next = torch.cat((scales_s1, means_s1), dim=1)

        mask_list = self.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)
        y_res_list_s1, y_q_list_s1, y_hat_list_s1, scale_list_s1 = [], [], [], []
        for i in range(2):
            if i == 0:
                y_res_i, y_q_i, y_hat_i, s_hat_i = self.process_with_mask(y_s1, scales_s1, means_s1, mask_list[i])
            else:
                y_hat_so_far = torch.sum(torch.stack(y_hat_list_s1), dim=0)
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = y_spatial_prior_s1(y_spatial_prior_adaptor_list_s1[i - 1](params), adaptive_params_list[i - 1])
                context_next = self.attn_s1(context, context_next)
                scales, means = context.chunk(2, 1)
                y_res_i, y_q_i, y_hat_i, s_hat_i = self.process_with_mask(y_s1, scales, means, mask_list[i])
            y_res_list_s1.append(y_res_i)
            y_q_list_s1.append(y_q_i)
            y_hat_list_s1.append(y_hat_i)
            scale_list_s1.append(s_hat_i)

        y_res = torch.sum(torch.stack(y_res_list_s1), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s1), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s1), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s1), dim=0)

        if write:
            y_q_write_list_s1 = [self.combine_for_writing_s1(x) for x in y_q_list_s1]
            scales_hat_write_list_s1 = [self.combine_for_writing_s1(x) for x in scale_list_s1]

        # Upscale to Scale 2 (2x downsample): 4-step coding
        y_res = self.recon_for_s2_s3(y_res, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        y_q = self.recon_for_s2_s3(y_q, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        y_hat = self.recon_for_s2_s3(y_hat, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        scales_hat = self.recon_for_s2_s3(scales_hat, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)

        cn_s, cn_m = context_next.chunk(2, 1)
        context = torch.cat(
            (
                self.recon_for_s2_s3(cn_s, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device),
                self.recon_for_s2_s3(cn_m, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device),
            ),
            dim=1,
        )

        mask_list_s1 = self.get_mask_for_s1(B, C, H, W, dtype, device)
        scales_s2 = self.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        means_s2 = self.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context = context + torch.cat((scales_s2, means_s2), dim=1)
        context_next = context_net[0](context)

        mask_list = self.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)[1:]
        y_res_list_s2, y_q_list_s2, y_hat_list_s2, scale_list_s2 = [y_res], [y_q], [y_hat], [scales_hat]
        for i in range(3):
            y_hat_so_far = torch.sum(torch.stack(y_hat_list_s2), dim=0)
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = y_spatial_prior_s2(y_spatial_prior_adaptor_list_s2[i - 1](params), adaptive_params_list[i + 1])
            context_next = self.attn_s2(context, context_next)
            scales, means = context.chunk(2, 1)
            y_res_i, y_q_i, y_hat_i, s_hat_i = self.process_with_mask(y_s2, scales, means, mask_list[i])
            y_res_list_s2.append(y_res_i)
            y_q_list_s2.append(y_q_i)
            y_hat_list_s2.append(y_hat_i)
            scale_list_s2.append(s_hat_i)

        y_res = torch.sum(torch.stack(y_res_list_s2), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s2), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s2), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s2), dim=0)

        if write:
            y_q_write_list_s2 = [self.combine_for_writing_s2(y_q_list_s2[i]) for i in range(1, len(y_q_list_s2))]
            scales_hat_write_list_s2 = [self.combine_for_writing_s2(scale_list_s2[i]) for i in range(1, len(scale_list_s2))]

        # Upscale to Scale 3 (full latent resolution): 8-step coding
        y_res = self.recon_for_s2_s3(y_res, mask_list_s2, B, C, H, W, dtype, device)
        y_q = self.recon_for_s2_s3(y_q, mask_list_s2, B, C, H, W, dtype, device)
        y_hat = self.recon_for_s2_s3(y_hat, mask_list_s2, B, C, H, W, dtype, device)
        scales_hat = self.recon_for_s2_s3(scales_hat, mask_list_s2, B, C, H, W, dtype, device)

        cn_s, cn_m = context_next.chunk(2, 1)
        context = torch.cat(
            (
                self.recon_for_s2_s3(cn_s, mask_list_s2, B, C, H, W, dtype, device),
                self.recon_for_s2_s3(cn_m, mask_list_s2, B, C, H, W, dtype, device),
            ),
            dim=1,
        )

        scales_s3 = self.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, H, W, dtype, device)
        means_s3 = self.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, H, W, dtype, device)
        context = context + torch.cat((scales_s3, means_s3), dim=1)
        context_next = context_net[1](context)

        mask_list = self.get_mask_eight_parts(B, C, H, W, dtype, device)[2:]
        y_res_list_s3, y_q_list_s3, y_hat_list_s3, scale_list_s3 = [y_res], [y_q], [y_hat], [scales_hat]
        for i in range(6):
            y_hat_so_far = torch.sum(torch.stack(y_hat_list_s3), dim=0)
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = y_spatial_prior_s3(y_spatial_prior_adaptor_list_s3[i - 1](params), adaptive_params_list[i + 4])
            context_next = self.attn_s3(context, context_next)
            scales, means = context.chunk(2, 1)
            y_res_i, y_q_i, y_hat_i, s_hat_i = self.process_with_mask(y, scales, means, mask_list[i])
            y_res_list_s3.append(y_res_i)
            y_q_list_s3.append(y_q_i)
            y_hat_list_s3.append(y_hat_i)
            scale_list_s3.append(s_hat_i)

        y_res = torch.sum(torch.stack(y_res_list_s3), dim=0)
        y_q = torch.sum(torch.stack(y_q_list_s3), dim=0)
        y_hat = torch.sum(torch.stack(y_hat_list_s3), dim=0)
        scales_hat = torch.sum(torch.stack(scale_list_s3), dim=0)

        if write:
            y_q_write_list_s3 = [self.combine_for_writing_s3(y_q_list_s3[i]) for i in range(1, len(y_q_list_s3))]
            scales_hat_write_list_s3 = [self.combine_for_writing_s3(scale_list_s3[i]) for i in range(1, len(scale_list_s3))]
            return (
                y_q_write_list_s1 + y_q_write_list_s2 + y_q_write_list_s3,
                scales_hat_write_list_s1 + scales_hat_write_list_s2 + scales_hat_write_list_s3,
            )

        return y_res, y_q, y_hat, scales_hat

    def compress(self, x: Tensor) -> Dict[str, Any]:
        y = self.g_a(x)
        z = self.h_a(y)
        z_res_hat = torch.round(z - self.means_hyper)
        indexes_z = self.build_indexes_z(z_res_hat.size())

        cdf_z = self.quantized_cdf_z.tolist()
        len_z = self.cdf_length_z.reshape(-1).int().tolist()
        off_z = self.offset_z.reshape(-1).int().tolist()

        encoder_z = BufferedRansEncoder()
        self.compress_symbols(z_res_hat, indexes_z, cdf_z, len_z, off_z, encoder_z)
        z_string = encoder_z.flush()

        z_hat = z_res_hat + self.means_hyper
        params = self.h_s(z_hat)
        y_q_write_list, scales_hat_write_list = self.forward_hpcm(
            y,
            params,
            self.y_spatial_prior_adaptor_list_s1,
            self.y_spatial_prior_s1_s2,
            self.y_spatial_prior_adaptor_list_s2,
            self.y_spatial_prior_s1_s2,
            self.y_spatial_prior_adaptor_list_s3,
            self.y_spatial_prior_s3,
            self.adaptive_params_list,
            self.context_net,
            write=True,
        )

        cdf_y = self.quantized_cdf_y.tolist()
        len_y = self.cdf_length_y.reshape(-1).int().tolist()
        off_y = self.offset_y.reshape(-1).int().tolist()

        encoder_y = BufferedRansEncoder()
        for y_q_w, sc_w in zip(y_q_write_list, scales_hat_write_list):
            indexes_w = self.build_indexes_conditional(sc_w)
            self.compress_symbols(y_q_w, indexes_w, cdf_y, len_y, off_y, encoder_y)
        y_string = encoder_y.flush()

        return {"strings": [[y_string], [z_string]], "shape": z_res_hat.size()[2:]}

    def decompress(self, strings: List[List[bytes]], shape: Tuple[int, int]) -> Dict[str, Tensor]:
        device = self.means_hyper.device
        y_str = strings[0][0] if isinstance(strings[0], (list, tuple)) else strings[0]
        z_str = strings[1][0] if isinstance(strings[1], (list, tuple)) else strings[1]

        output_size = (1, self.scales_hyper.size(1), *shape)
        indexes_z = self.build_indexes_z(output_size).to(device)

        cdf_z = self.quantized_cdf_z.tolist()
        len_z = self.cdf_length_z.reshape(-1).int().tolist()
        off_z = self.offset_z.reshape(-1).int().tolist()

        decoder_z = RansDecoder()
        decoder_z.set_stream(z_str)
        z_res_hat = self.decompress_symbols(indexes_z, cdf_z, len_z, off_z, decoder_z)
        z_hat = z_res_hat + self.means_hyper

        params = self.h_s(z_hat)
        decoder_y = RansDecoder()
        decoder_y.set_stream(y_str)
        y_hat = self.decompress_hpcm(params, decoder_y)
        x_hat = self.g_s(y_hat).clamp_(0.0, 1.0)
        return {"x_hat": x_hat}

    def decompress_hpcm(self, common_params: Tensor, decoder_y) -> Tensor:
        cdf_y = self.quantized_cdf_y.tolist()
        len_y = self.cdf_length_y.reshape(-1).int().tolist()
        off_y = self.offset_y.reshape(-1).int().tolist()

        scales_all, means_all = common_params.chunk(2, 1)
        dtype = means_all.dtype
        device = means_all.device
        B, C, H, W = means_all.size()

        mask_list_s2 = self.get_mask_for_s2(B, C, H, W, dtype, device)
        mask_list_rec_s2 = self.get_mask_for_rec_s2(B, C, H // 2, W // 2, dtype, device)

        scales_s2 = self.get_s1_s2_with_mask(scales_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        scales_s1 = self.get_s1_s2_with_mask(scales_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        means_s2 = self.get_s1_s2_with_mask(means_all, mask_list_s2, B, C, H // 2, W // 2, reduce=8)
        means_s1 = self.get_s1_s2_with_mask(means_s2, mask_list_rec_s2, B, C, H // 4, W // 4, reduce=4)
        context_next = torch.cat((scales_s1, means_s1), dim=1)

        mask_list = self.get_mask_two_parts(B, C, H // 4, W // 4, dtype, device)
        for i in range(2):
            if i == 0:
                scales_r = self.combine_for_writing_s1(scales_s1 * mask_list[i])
                indexes_r = self.build_indexes_conditional(scales_r)
                y_q_r = self.decompress_symbols(indexes_r, cdf_y, len_y, off_y, decoder_y)
                y_hat_so_far = (torch.cat([y_q_r] * 2, dim=1) + means_s1) * mask_list[i]
            else:
                params = torch.cat((context_next, y_hat_so_far), dim=1)
                context = self.y_spatial_prior_s1_s2(
                    self.y_spatial_prior_adaptor_list_s1[i - 1](params), self.adaptive_params_list[i - 1]
                )
                context_next = self.attn_s1(context, context_next)
                scales, means = context.chunk(2, 1)
                scales_r = self.combine_for_writing_s1(scales * mask_list[i])
                indexes_r = self.build_indexes_conditional(scales_r)
                y_q_r = self.decompress_symbols(indexes_r, cdf_y, len_y, off_y, decoder_y)
                y_hat_so_far = y_hat_so_far + (torch.cat([y_q_r] * 2, dim=1) + means) * mask_list[i]

        y_hat_so_far = self.recon_for_s2_s3(y_hat_so_far, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        cn_s, cn_m = context_next.chunk(2, 1)
        context = torch.cat(
            (
                self.recon_for_s2_s3(cn_s, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device),
                self.recon_for_s2_s3(cn_m, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device),
            ),
            dim=1,
        )

        mask_list_s1 = self.get_mask_for_s1(B, C, H, W, dtype, device)
        scales_s2 = self.get_s2_hyper_with_mask(scales_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        means_s2 = self.get_s2_hyper_with_mask(means_all, mask_list_s1, mask_list_s2, mask_list_rec_s2, B, C, H // 2, W // 2, dtype, device)
        context = context + torch.cat((scales_s2, means_s2), dim=1)
        context_next = self.context_net[0](context)

        mask_list = self.get_mask_four_parts(B, C, H // 2, W // 2, dtype, device)[1:]
        for i in range(3):
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = self.y_spatial_prior_s1_s2(
                self.y_spatial_prior_adaptor_list_s2[i - 1](params), self.adaptive_params_list[i + 1]
            )
            context_next = self.attn_s2(context, context_next)
            scales, means = context.chunk(2, 1)
            scales_r = self.combine_for_writing_s2(scales * mask_list[i])
            indexes_r = self.build_indexes_conditional(scales_r)
            y_q_r = self.decompress_symbols(indexes_r, cdf_y, len_y, off_y, decoder_y)
            y_hat_so_far = y_hat_so_far + (torch.cat([y_q_r] * 4, dim=1) + means) * mask_list[i]

        y_hat_so_far = self.recon_for_s2_s3(y_hat_so_far, mask_list_s2, B, C, H, W, dtype, device)
        cn_s, cn_m = context_next.chunk(2, 1)
        context = torch.cat(
            (
                self.recon_for_s2_s3(cn_s, mask_list_s2, B, C, H, W, dtype, device),
                self.recon_for_s2_s3(cn_m, mask_list_s2, B, C, H, W, dtype, device),
            ),
            dim=1,
        )

        scales_s3 = self.get_s3_hyper_with_mask(scales_all, mask_list_s2, B, C, H, W, dtype, device)
        means_s3 = self.get_s3_hyper_with_mask(means_all, mask_list_s2, B, C, H, W, dtype, device)
        context = context + torch.cat((scales_s3, means_s3), dim=1)
        context_next = self.context_net[1](context)

        mask_list = self.get_mask_eight_parts(B, C, H, W, dtype, device)[2:]
        for i in range(6):
            params = torch.cat((context_next, y_hat_so_far), dim=1)
            context = self.y_spatial_prior_s3(
                self.y_spatial_prior_adaptor_list_s3[i - 1](params), self.adaptive_params_list[i + 4]
            )
            context_next = self.attn_s3(context, context_next)
            scales, means = context.chunk(2, 1)
            scales_r = self.combine_for_writing_s3(scales * mask_list[i])
            indexes_r = self.build_indexes_conditional(scales_r)
            y_q_r = self.decompress_symbols(indexes_r, cdf_y, len_y, off_y, decoder_y)
            y_hat_so_far = y_hat_so_far + (torch.cat([y_q_r] * 8, dim=1) + means) * mask_list[i]

        return y_hat_so_far
