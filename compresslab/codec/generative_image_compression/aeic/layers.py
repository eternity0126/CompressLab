"""AEIC PixelCodec (AEIC-ME and AEIC-SE) building blocks."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from compresslab.ans import BufferedRansEncoder, RansDecoder
from compresslab.core.entropy_models import EntropyBottleneck, GaussianConditional
from compresslab.core.models import CompressionModel, update_registered_buffers

SCALES_MIN = 0.11
SCALES_MAX = 256.0
SCALES_LEVELS = 64


def get_scale_table(min_val: float = SCALES_MIN, max_val: float = SCALES_MAX, levels: int = SCALES_LEVELS) -> Tensor:
    return torch.exp(torch.linspace(math.log(min_val), math.log(max_val), levels))


class InceptionDWConv2d(nn.Module):
    def __init__(self, split_indexes, square_kernel_size: int = 3, band_kernel_size: int = 11):
        super().__init__()
        self.dwconv_hw = nn.Conv2d(
            split_indexes[1], split_indexes[1], square_kernel_size, padding=square_kernel_size // 2, groups=split_indexes[1]
        )
        self.dwconv_w = nn.Conv2d(
            split_indexes[2], split_indexes[2], kernel_size=(1, band_kernel_size), padding=(0, band_kernel_size // 2), groups=split_indexes[2]
        )
        self.dwconv_h = nn.Conv2d(
            split_indexes[3], split_indexes[3], kernel_size=(band_kernel_size, 1), padding=(band_kernel_size // 2, 0), groups=split_indexes[3]
        )
        self.split_indexes = split_indexes

    def forward(self, x: Tensor) -> Tensor:
        id_x, x_hw, x_w, x_h = torch.split(x, self.split_indexes, dim=1)
        return torch.cat((id_x, self.dwconv_hw(x_hw), self.dwconv_w(x_w), self.dwconv_h(x_h)), dim=1)


class InceptionNeXt(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.depthconv = InceptionDWConv2d((in_ch - (in_ch // 8) * 3, in_ch // 8, in_ch // 8, in_ch // 8))
        self.conv1 = nn.Conv2d(in_ch, in_ch * 2, 1)
        self.conv2 = nn.Conv2d(in_ch * 2, in_ch, 1)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.depthconv(x)
        x = self.conv2(self.act(self.conv1(x)))
        return x + shortcut


class GatedCNNBlock(nn.Module):
    def __init__(self, in_ch: int, expansion_ratio: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(in_ch, eps=1e-6)
        hidden = int(expansion_ratio * in_ch)
        self.fc1 = nn.Conv2d(in_ch, hidden * 2, 1)
        self.act = nn.GELU()
        self.conv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.fc2 = nn.Conv2d(hidden, in_ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x1, x2 = self.fc1(x).chunk(2, 1)
        x = self.fc2(self.act(x1) * self.conv(x2))
        return x + shortcut


class StarBlock(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 2):
        super().__init__()
        self.dwconv = InceptionDWConv2d((dim - (dim // 8) * 3, dim // 8, dim // 8, dim // 8))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Conv2d(dim, mlp_ratio * dim * 2, 1)
        self.fc2 = nn.Conv2d(mlp_ratio * dim, dim, 1)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x1, x2 = self.fc1(x).chunk(2, 1)
        x = self.fc2(self.act(x1) * x2)
        return x + shortcut


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.blocks = nn.Sequential(InceptionNeXt(in_ch), GatedCNNBlock(in_ch))

    def forward(self, x: Tensor) -> Tensor:
        return self.blocks(x)


class Downsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch // 4, kernel_size=3, stride=1, padding=1),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, stride=1, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.body(x)


class Adapter(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = (in_ch + out_ch) // 2
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1),
            nn.GELU(),
            nn.Conv2d(mid, mid, 5, padding=2, groups=mid),
            nn.GELU(),
            nn.Conv2d(mid, out_ch, 1),
        )
        self.branch2 = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.branch1(x) + self.branch2(x)


class AnalysisTransform_Shallow(nn.Module):
    def __init__(self):
        super().__init__()
        self.analysis_transform = nn.Sequential(
            Downsample(3, 32),
            StarBlock(32),
            Downsample(32, 64),
            StarBlock(64),
            Downsample(64, 128),
            StarBlock(128),
            Downsample(128, 192),
            StarBlock(192),
            Downsample(192, 256),
            StarBlock(256),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.analysis_transform(x)


class AnalysisTransform_Moderate(nn.Module):
    def __init__(self):
        super().__init__()
        self.analysis_transform = nn.Sequential(
            Downsample(3, 64),
            StarBlock(64),
            StarBlock(64),
            Downsample(64, 128),
            StarBlock(128),
            StarBlock(128),
            Downsample(128, 192),
            StarBlock(192),
            StarBlock(192),
            Downsample(192, 256),
            StarBlock(256),
            StarBlock(256),
            Downsample(256, 320),
            StarBlock(320),
            StarBlock(320),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.analysis_transform(x)


class SynthesisTransform(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.synthesis_transform = nn.Sequential(
            Adapter(in_ch, 1024),
            StarBlock(1024),
            StarBlock(1024),
            Upsample(1024, 768),
            StarBlock(768),
            StarBlock(768),
            Upsample(768, 512),
            StarBlock(512),
            StarBlock(512),
            Adapter(512, 576),
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        out = self.synthesis_transform(x)
        return out[:, :320, :, :], out[:, 320:, :, :]


class HyperAnalysis(nn.Module):
    def __init__(self, M: int = 320):
        super().__init__()
        self.reduction = nn.Sequential(
            Downsample(M, M // 2),
            StarBlock(M // 2),
            StarBlock(M // 2),
            Downsample(M // 2, M // 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.reduction(x)


class HyperSynthesis(nn.Module):
    def __init__(self, M: int = 320):
        super().__init__()
        self.increase = nn.Sequential(
            Upsample(M // 2, M // 2),
            StarBlock(M // 2),
            StarBlock(M // 2),
            Upsample(M // 2, M),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.increase(x)


class SpatialContext(nn.Module):
    def __init__(self, in_ch: int, depth: int):
        super().__init__()
        self.block = nn.Sequential(*[BasicBlock(in_ch) for _ in range(depth)])

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class PixelCodec(CompressionModel):
    """AEIC Pixel-space encoder + 4-step spatial-channel entropy model."""

    def __init__(self, codec_type: str = "AEIC-ME"):
        super().__init__()
        if codec_type == "AEIC-ME":
            M = 320
            context_dim = M * 3
            context_depth = 4
            self.g_a = AnalysisTransform_Moderate()
        elif codec_type == "AEIC-SE":
            M = 256
            context_dim = M * 2
            context_depth = 3
            self.g_a = AnalysisTransform_Shallow()
        else:
            raise ValueError(f"Unsupported AEIC codec_type: {codec_type!r}. Expected 'AEIC-ME' or 'AEIC-SE'.")

        self.codec_type = codec_type
        self.y_channel = M
        self.g_s = SynthesisTransform(in_ch=M)
        self.h_a = HyperAnalysis(M=M)
        self.h_s = HyperSynthesis(M=M)

        self.adapter_in = nn.ModuleList(Adapter(M, context_dim) for _ in range(4))
        self.g_c = SpatialContext(context_dim, context_depth)
        self.adapter_out = nn.ModuleList(Adapter(context_dim, M * 2) for _ in range(4))

        self.entropy_bottleneck = EntropyBottleneck(M // 2)
        self.gaussian_conditional = GaussianConditional(None)
        self.masks: Dict[str, List[Tensor]] = {}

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

    def get_mask_four_parts(self, batch: int, channel: int, height: int, width: int, device) -> List[Tensor]:
        key = f"{batch}_{channel}x{width}x{height}"
        if key not in self.masks:
            patterns = (((1.0, 0.0), (0.0, 0.0)), ((0.0, 1.0), (0.0, 0.0)), ((0.0, 0.0), (1.0, 0.0)), ((0.0, 0.0), (0.0, 1.0)))
            ms = [
                torch.tensor(p, device=device).repeat((height + 1) // 2, (width + 1) // 2)[:height, :width].unsqueeze(0).unsqueeze(0)
                for p in patterns
            ]
            m0, m1, m2, m3 = ms
            ones = torch.ones((batch, channel // 4, height, width), device=device)
            self.masks[key] = [
                torch.cat((ones * m0, ones * m1, ones * m2, ones * m3), dim=1),
                torch.cat((ones * m3, ones * m2, ones * m1, ones * m0), dim=1),
                torch.cat((ones * m2, ones * m3, ones * m0, ones * m1), dim=1),
                torch.cat((ones * m1, ones * m0, ones * m3, ones * m2), dim=1),
            ]
        return [m.to(device) for m in self.masks[key]]

    @staticmethod
    def _squeeze_4(latent: Tensor) -> Tensor:
        g1, g2, g3, g4 = latent.chunk(4, 1)
        return (g1 + g2) + (g3 + g4)

    @staticmethod
    def _unsqueeze_4(latent_sq: Tensor, mask: Tensor) -> Tensor:
        m1, m2, m3, m4 = mask.chunk(4, 1)
        return torch.cat((latent_sq * m1, latent_sq * m2, latent_sq * m3, latent_sq * m4), dim=1)

    def inference(self, x: Tensor) -> Tuple[Tensor, Tensor, Dict[str, Tensor]]:
        """Forward evaluation returning ``(l_T, residual, likelihoods)``."""
        y_h, y_w = x.shape[2] // 32, x.shape[3] // 32
        z_h, z_w = math.ceil(y_h / 4), math.ceil(y_w / 4)
        pad_h, pad_w = z_h * 4 - y_h, z_w * 4 - y_w

        y = self.g_a(x)
        y_padded = F.pad(y, pad=(0, pad_w, 0, pad_h), mode="constant")
        z = self.h_a(y_padded)

        _, z_likelihoods = self.entropy_bottleneck(z, training=False)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = torch.round(z - z_offset) + z_offset

        b, c, h, w = y.shape
        masks = self.get_mask_four_parts(b, c, h, w, device=y.device)

        base = self.h_s(z_hat)[:, :, :y_h, :y_w]
        scales_all = torch.zeros_like(y)
        means_all = torch.zeros_like(y)

        for i in range(4):
            means_supp, scales_supp = self.adapter_out[i](self.g_c(self.adapter_in[i](base))).chunk(2, 1)
            means_i = means_supp * masks[i]
            scales_i = scales_supp * masks[i]
            y_i = y * masks[i]
            y_hat_i = torch.round(y_i - means_i) + means_i
            scales_all = scales_all + scales_i
            means_all = means_all + means_i
            base = base * (1 - masks[i]) + y_hat_i

        _, y_likelihoods = self.gaussian_conditional(y, scales_all, means_all, training=False)
        l_T, residual = self.g_s(base)
        return l_T, residual, {"y": y_likelihoods, "z": z_likelihoods}

    @torch.no_grad()
    def compress(self, x: Tensor) -> Dict[str, object]:
        y_h, y_w = x.shape[2] // 32, x.shape[3] // 32
        z_h, z_w = math.ceil(y_h / 4), math.ceil(y_w / 4)
        pad_h, pad_w = z_h * 4 - y_h, z_w * 4 - y_w

        y = self.g_a(x)
        y_padded = F.pad(y, (0, pad_w, 0, pad_h), mode="reflect")
        z = self.h_a(y_padded)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        masks = self.get_mask_four_parts(x.shape[0], self.y_channel, y_h, y_w, device=x.device)
        base = self.h_s(z_hat)[:, :, :y_h, :y_w]

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()

        encoder = BufferedRansEncoder()
        symbols_list: List[int] = []
        indexes_list: List[int] = []

        for i in range(4):
            means_supp, scales_supp = self.adapter_out[i](self.g_c(self.adapter_in[i](base))).chunk(2, 1)
            means_i = means_supp * masks[i]
            scales_i = scales_supp * masks[i]
            y_i = y * masks[i]

            y_sq = self._squeeze_4(y_i)
            s_sq = self._squeeze_4(scales_i)
            m_sq = self._squeeze_4(means_i)
            idx = self.gaussian_conditional.build_indexes(s_sq)
            y_q_sq = self.gaussian_conditional.quantize(y_sq, "symbols", m_sq)
            symbols_list.extend(y_q_sq.reshape(-1).tolist())
            indexes_list.extend(idx.reshape(-1).tolist())

            if i < 3:
                y_hat_i = self._unsqueeze_4(y_q_sq + m_sq, masks[i])
                base = base * (1 - masks[i]) + y_hat_i

        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        y_string = encoder.flush()
        return {"strings": [[y_string], z_strings], "shape": (z_h, z_w, y_h, y_w)}

    @torch.no_grad()
    def decompress(self, strings: List[List[bytes]], shape: Tuple[int, int, int, int]) -> Tuple[Tensor, Tensor]:
        z_h, z_w, y_h, y_w = shape
        z_hat = self.entropy_bottleneck.decompress(strings[1], (z_h, z_w))
        masks = self.get_mask_four_parts(z_hat.shape[0], self.y_channel, y_h, y_w, device=z_hat.device)
        base = self.h_s(z_hat)[:, :, :y_h, :y_w]

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()

        decoder = RansDecoder()
        decoder.set_stream(strings[0][0])

        for i in range(4):
            means_supp, scales_supp = self.adapter_out[i](self.g_c(self.adapter_in[i](base))).chunk(2, 1)
            means_i = means_supp * masks[i]
            scales_i = scales_supp * masks[i]

            s_sq = self._squeeze_4(scales_i)
            m_sq = self._squeeze_4(means_i)
            idx = self.gaussian_conditional.build_indexes(s_sq)
            rv = decoder.decode_stream(idx.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
            rv = torch.tensor(rv, dtype=m_sq.dtype, device=m_sq.device).reshape(s_sq.shape)
            y_hat_i = self._unsqueeze_4(self.gaussian_conditional.dequantize(rv, m_sq), masks[i])
            base = base * (1 - masks[i]) + y_hat_i

        return self.g_s(base)
