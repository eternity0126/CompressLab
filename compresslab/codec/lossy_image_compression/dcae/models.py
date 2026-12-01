"""DCAE

Paper: Learned Image Compression with Dictionary-based Entropy Model (CVPR 2025)
Paper URL: https://arxiv.org/abs/2504.00496
GitHub: https://github.com/LabShuHangGU/DCAE
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from compresslab.ans import BufferedRansEncoder, RansDecoder
from compresslab.core.entropy_models import EntropyBottleneck, GaussianConditional
from compresslab.core.models import CompressionModel, update_registered_buffers

from .layers import (
    MutiScaleDictionaryCrossAttentionGLU,
    ResScaleConvolutionGateBlock,
    ResidualBottleneckBlockWithStride,
    ResidualBottleneckBlockWithUpsample,
    SwinBlockWithConvMulti,
    conv,
    deconv,
    get_scale_table,
    ste_round,
)


class DCAE(CompressionModel):
    """DCAE: Dictionary-based Cross-Attention Entropy Model (CVPR 2025)."""

    downsampling_factor: int = 128

    def __init__(
        self,
        head_dim: Sequence[int] = (8, 16, 32, 32, 16, 8),
        drop_path_rate: float = 0.0,
        N: int = 192,
        M: int = 320,
        num_slices: int = 5,
        max_support_slices: int = 5,
        feature_dim: Sequence[int] = (96, 144, 256),
        block_num: Sequence[int] = (1, 2, 12),
        dict_num: int = 128,
        dict_head_num: int = 20,
        **kwargs,
    ):
        super().__init__()
        self.head_dim = list(head_dim)
        self.window_size = 8
        self.num_slices = num_slices
        self.max_support_slices = max_support_slices
        self.M = M

        input_image_channel = 3
        output_image_channel = 3
        feature_dim = list(feature_dim)
        block_num = list(block_num)

        dict_dim = 32 * dict_head_num
        self.dt = nn.Parameter(torch.randn([dict_num, dict_dim]), requires_grad=True)

        prior_dim = M
        mlp_rate = 4
        qkv_bias = True
        self.dt_cross_attention = nn.ModuleList(
            MutiScaleDictionaryCrossAttentionGLU(
                input_dim=M * 2 + (M // self.num_slices) * i,
                output_dim=M,
                head_num=dict_head_num,
                mlp_rate=mlp_rate,
                qkv_bias=qkv_bias,
            )
            for i in range(num_slices)
        )

        self.m_down1 = [
            SwinBlockWithConvMulti(
                feature_dim[0], feature_dim[0], self.head_dim[0], self.window_size, 0, ResScaleConvolutionGateBlock, block_num=block_num[0]
            ),
            ResidualBottleneckBlockWithStride(feature_dim[0], feature_dim[1]),
        ]
        self.m_down2 = [
            SwinBlockWithConvMulti(
                feature_dim[1], feature_dim[1], self.head_dim[1], self.window_size, 0, ResScaleConvolutionGateBlock, block_num=block_num[1]
            ),
            ResidualBottleneckBlockWithStride(feature_dim[1], feature_dim[2]),
        ]
        self.m_down3 = [
            SwinBlockWithConvMulti(
                feature_dim[2], feature_dim[2], self.head_dim[2], self.window_size, 0, ResScaleConvolutionGateBlock, block_num=block_num[2]
            ),
            conv(feature_dim[2], M, kernel_size=5, stride=2),
        ]

        self.m_up1 = [
            SwinBlockWithConvMulti(
                feature_dim[2], feature_dim[2], self.head_dim[3], self.window_size, 0, ResScaleConvolutionGateBlock, block_num=block_num[2]
            ),
            ResidualBottleneckBlockWithUpsample(feature_dim[2], feature_dim[1]),
        ]
        self.m_up2 = [
            SwinBlockWithConvMulti(
                feature_dim[1], feature_dim[1], self.head_dim[4], self.window_size, 0, ResScaleConvolutionGateBlock, block_num=block_num[1]
            ),
            ResidualBottleneckBlockWithUpsample(feature_dim[1], feature_dim[0]),
        ]
        self.m_up3 = [
            SwinBlockWithConvMulti(
                feature_dim[0], feature_dim[0], self.head_dim[5], self.window_size, 0, ResScaleConvolutionGateBlock, block_num=block_num[0]
            ),
            ResidualBottleneckBlockWithUpsample(feature_dim[0], output_image_channel),
        ]

        self.g_a = nn.Sequential(
            *[ResidualBottleneckBlockWithStride(input_image_channel, feature_dim[0])]
            + self.m_down1
            + self.m_down2
            + self.m_down3
        )
        self.g_s = nn.Sequential(
            *[deconv(M, feature_dim[2], kernel_size=5, stride=2)]
            + self.m_up1
            + self.m_up2
            + self.m_up3
        )

        self.ha_down = [
            SwinBlockWithConvMulti(N, N, 32, 4, 0, ResScaleConvolutionGateBlock, block_num=1),
            conv(N, 192, kernel_size=3, stride=2),
        ]
        self.h_a = nn.Sequential(*[ResidualBottleneckBlockWithStride(M, N)] + self.ha_down)

        self.hs_up1 = [
            SwinBlockWithConvMulti(N, N, 32, 4, 0, ResScaleConvolutionGateBlock, block_num=1),
            ResidualBottleneckBlockWithUpsample(N, M),
        ]
        self.h_z_s1 = nn.Sequential(*[deconv(192, N, kernel_size=3, stride=2)] + self.hs_up1)

        self.hs_up2 = [
            SwinBlockWithConvMulti(N, N, 32, 4, 0, ResScaleConvolutionGateBlock, block_num=1),
            ResidualBottleneckBlockWithUpsample(N, M),
        ]
        self.h_z_s2 = nn.Sequential(*[deconv(192, N, kernel_size=3, stride=2)] + self.hs_up2)

        slice_dim = M // self.num_slices
        self.cc_mean_transforms = nn.ModuleList(
            nn.Sequential(
                conv(M * 2 + slice_dim * min(i, 5) + prior_dim, 224, stride=1, kernel_size=3),
                nn.GELU(),
                conv(224, 128, stride=1, kernel_size=3),
                nn.GELU(),
                conv(128, slice_dim, stride=1, kernel_size=3),
            )
            for i in range(self.num_slices)
        )
        self.cc_scale_transforms = nn.ModuleList(
            nn.Sequential(
                conv(M * 2 + slice_dim * min(i, 5) + prior_dim, 224, stride=1, kernel_size=3),
                nn.GELU(),
                conv(224, 128, stride=1, kernel_size=3),
                nn.GELU(),
                conv(128, slice_dim, stride=1, kernel_size=3),
            )
            for i in range(self.num_slices)
        )
        self.lrp_transforms = nn.ModuleList(
            nn.Sequential(
                conv(M * 2 + slice_dim * min(i + 1, 6) + prior_dim, 224, stride=1, kernel_size=3),
                nn.GELU(),
                conv(224, 128, stride=1, kernel_size=3),
                nn.GELU(),
                conv(128, slice_dim, stride=1, kernel_size=3),
            )
            for i in range(self.num_slices)
        )

        self.entropy_bottleneck = EntropyBottleneck(192)
        self.gaussian_conditional = GaussianConditional(None)

    def update(self, scale_table: Optional[Tensor] = None, force: bool = False, update_quantiles: bool = False) -> bool:
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= super().update(force=force, update_quantiles=update_quantiles)
        return updated

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if any(k.startswith("gaussian_conditional.") for k in state_dict):
            update_registered_buffers(
                self.gaussian_conditional,
                "gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                state_dict,
                policy="resize",
            )
        if any(k.startswith("entropy_bottleneck.") for k in state_dict):
            update_registered_buffers(
                self.entropy_bottleneck,
                "entropy_bottleneck",
                ["_quantized_cdf", "_offset", "_cdf_length"],
                state_dict,
                policy="resize",
            )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def forward(self, x: Tensor) -> Dict[str, Any]:
        b = x.size(0)
        dt = self.dt.repeat([b, 1, 1])
        y = self.g_a(x)
        y_shape = y.shape[2:]

        z = self.h_a(y)
        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = ste_round(z - z_offset) + z_offset

        latent_scales = self.h_z_s1(z_hat)
        latent_means = self.h_z_s2(z_hat)

        y_slices = y.chunk(self.num_slices, 1)
        y_hat_slices: List[Tensor] = []
        y_likelihood: List[Tensor] = []

        for slice_index, y_slice in enumerate(y_slices):
            support_slices = y_hat_slices if self.max_support_slices < 0 else y_hat_slices[: self.max_support_slices]
            query = torch.cat([latent_scales, latent_means] + support_slices, dim=1)
            dict_info = self.dt_cross_attention[slice_index](query, dt)
            support = torch.cat([query, dict_info], dim=1)

            mu = self.cc_mean_transforms[slice_index](support)[:, :, : y_shape[0], : y_shape[1]]
            scale = self.cc_scale_transforms[slice_index](support)[:, :, : y_shape[0], : y_shape[1]]

            _, y_slice_likelihood = self.gaussian_conditional(y_slice, scale, mu)
            y_likelihood.append(y_slice_likelihood)
            y_hat_slice = ste_round(y_slice - mu) + mu

            lrp_support = torch.cat([support, y_hat_slice], dim=1)
            lrp = 0.5 * torch.tanh(self.lrp_transforms[slice_index](lrp_support))
            y_hat_slice = y_hat_slice + lrp
            y_hat_slices.append(y_hat_slice)

        y_hat = torch.cat(y_hat_slices, dim=1)
        y_likelihoods = torch.cat(y_likelihood, dim=1)
        x_hat = self.g_s(y_hat)

        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
        }

    def compress(self, x: Tensor) -> Dict[str, Any]:
        b = x.size(0)
        dt = self.dt.repeat([b, 1, 1])
        y = self.g_a(x)
        y_shape = y.shape[2:]

        z = self.h_a(y)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        latent_scales = self.h_z_s1(z_hat)
        latent_means = self.h_z_s2(z_hat)

        y_slices = y.chunk(self.num_slices, 1)
        y_hat_slices: List[Tensor] = []

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()

        encoder = BufferedRansEncoder()
        symbols_list: List[int] = []
        indexes_list: List[int] = []

        for slice_index, y_slice in enumerate(y_slices):
            support_slices = y_hat_slices if self.max_support_slices < 0 else y_hat_slices[: self.max_support_slices]
            query = torch.cat([latent_scales, latent_means] + support_slices, dim=1)
            dict_info = self.dt_cross_attention[slice_index](query, dt)
            support = torch.cat([query, dict_info], dim=1)

            mu = self.cc_mean_transforms[slice_index](support)[:, :, : y_shape[0], : y_shape[1]]
            scale = self.cc_scale_transforms[slice_index](support)[:, :, : y_shape[0], : y_shape[1]]

            index = self.gaussian_conditional.build_indexes(scale)
            y_q_slice = self.gaussian_conditional.quantize(y_slice, "symbols", mu)
            y_hat_slice = y_q_slice + mu

            symbols_list.extend(y_q_slice.reshape(-1).tolist())
            indexes_list.extend(index.reshape(-1).tolist())

            lrp_support = torch.cat([support, y_hat_slice], dim=1)
            lrp = 0.5 * torch.tanh(self.lrp_transforms[slice_index](lrp_support))
            y_hat_slice = y_hat_slice + lrp
            y_hat_slices.append(y_hat_slice)

        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        y_string = encoder.flush()
        return {"strings": [[y_string], z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings: List[List[bytes]], shape: Tuple[int, int]) -> Dict[str, Tensor]:
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        latent_scales = self.h_z_s1(z_hat)
        latent_means = self.h_z_s2(z_hat)
        b = z_hat.size(0)
        dt = self.dt.repeat([b, 1, 1])
        y_shape = [z_hat.shape[2] * 4, z_hat.shape[3] * 4]

        y_string = strings[0][0]
        y_hat_slices: List[Tensor] = []

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()

        decoder = RansDecoder()
        decoder.set_stream(y_string)

        for slice_index in range(self.num_slices):
            support_slices = y_hat_slices if self.max_support_slices < 0 else y_hat_slices[: self.max_support_slices]
            query = torch.cat([latent_scales, latent_means] + support_slices, dim=1)
            dict_info = self.dt_cross_attention[slice_index](query, dt)
            support = torch.cat([query, dict_info], dim=1)

            mu = self.cc_mean_transforms[slice_index](support)[:, :, : y_shape[0], : y_shape[1]]
            scale = self.cc_scale_transforms[slice_index](support)[:, :, : y_shape[0], : y_shape[1]]

            index = self.gaussian_conditional.build_indexes(scale)
            rv = decoder.decode_stream(index.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
            rv = torch.tensor(rv, dtype=mu.dtype, device=mu.device).reshape(b, -1, y_shape[0], y_shape[1])
            y_hat_slice = self.gaussian_conditional.dequantize(rv, mu)

            lrp_support = torch.cat([support, y_hat_slice], dim=1)
            lrp = 0.5 * torch.tanh(self.lrp_transforms[slice_index](lrp_support))
            y_hat_slice = y_hat_slice + lrp
            y_hat_slices.append(y_hat_slice)

        y_hat = torch.cat(y_hat_slices, dim=1)
        x_hat = self.g_s(y_hat).clamp_(0.0, 1.0)
        return {"x_hat": x_hat}
