"""DiT-IC latent codec, condition alignment, and 1-step adaptive scheduler modules."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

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


def ste_round(x: Tensor) -> Tensor:
    return (torch.round(x) - x).detach() + x


def get_scale_table(min_val: float = SCALES_MIN, max_val: float = SCALES_MAX, levels: int = SCALES_LEVELS) -> Tensor:
    return torch.exp(torch.linspace(math.log(min_val), math.log(max_val), levels))


class WSiLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(4.0 * x) * x


class WSiLUChunkAdd(nn.Module):
    def __init__(self):
        super().__init__()
        self.silu = WSiLU()

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.silu(x).chunk(2, 1)
        return x1 + x2


class DepthConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, shortcut: bool = False, force_adaptor: bool = False):
        super().__init__()
        self.adaptor = nn.Conv2d(in_ch, out_ch, 1) if (in_ch != out_ch or force_adaptor) else None
        self.shortcut = shortcut
        self.dc = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1),
            WSiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch),
            nn.Conv2d(out_ch, out_ch, 1),
        )
        self.ffn = nn.Sequential(
            nn.Conv2d(out_ch, out_ch * 4, 1),
            WSiLUChunkAdd(),
            nn.Conv2d(out_ch * 2, out_ch, 1),
        )
        self.proxy = None

    def forward(self, x: Tensor, quant_step=None, to_cat=None, cat_at_front: bool = True) -> Tensor:
        if self.adaptor is not None:
            x = self.adaptor(x)
        out = self.dc(x) + x
        out = self.ffn(out) + out
        if self.shortcut:
            out = out + x
        if quant_step is not None:
            out = out * quant_step
        if to_cat is not None:
            out = torch.cat((to_cat, out), dim=1) if cat_at_front else torch.cat((out, to_cat), dim=1)
        return out


class SubpelConv2x(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, padding: int = 0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=kernel_size, padding=padding),
            nn.PixelShuffle(2),
        )
        self.padding = padding
        self.proxy = None

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class ResidualBlockWithStride2(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, 2, stride=2)
        self.conv = DepthConvBlock(out_ch, out_ch, shortcut=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(self.down(x))


class ResidualBlockUpsample2(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = SubpelConv2x(in_ch, out_ch, 1)
        self.conv = DepthConvBlock(out_ch, out_ch, shortcut=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(self.up(x))


class Downsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.branch1 = self.down

    def forward(self, x: Tensor) -> Tensor:
        return self.down(x)


class Upsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=1, padding=0),
            nn.PixelShuffle(2),
        )
        self.branch1 = self.up

    def forward(self, x: Tensor) -> Tensor:
        return self.up(x)


class AnalysisTransform(nn.Module):
    def __init__(self, ch_emd: int = 32, channel: int = 320):
        super().__init__()
        self.pre1 = nn.Sequential(nn.Conv2d(ch_emd, 128, kernel_size=3, padding=1))
        self.pre2 = nn.Sequential(Downsample(320, 64))
        self.analysis_transform = nn.Sequential(
            DepthConvBlock(192, 192),
            DepthConvBlock(192, 192),
            Downsample(192, 320),
            DepthConvBlock(320, 320),
            DepthConvBlock(320, channel),
        )

    def forward(self, latent: Tensor, latent2: Tensor) -> Tensor:
        x = torch.cat((self.pre1(latent), self.pre2(latent2)), dim=1)
        return self.analysis_transform(x)


class SynthesisTransform(nn.Module):
    def __init__(self, channel: int = 320, channel_out: int = 32):
        super().__init__()
        self.synthesis_transform = nn.Sequential(
            DepthConvBlock(channel, 320),
            DepthConvBlock(320, 320),
            DepthConvBlock(320, 320),
            Upsample(320, 320),
            nn.Conv2d(320, channel_out, kernel_size=3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.synthesis_transform(x)


class SynthesisTransform2(nn.Module):
    def __init__(self, channel: int = 320, channel_out: int = 32):
        super().__init__()
        self.synthesis_transform = nn.Sequential(
            DepthConvBlock(channel, 320),
            DepthConvBlock(320, 320),
            DepthConvBlock(320, 320),
            Upsample(320, 192),
            nn.Conv2d(192, channel_out, kernel_size=3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.synthesis_transform(x)


class AuxDecoder(nn.Module):
    def __init__(self, ch_emd: int = 32, channel: int = 320):
        super().__init__()
        self.block = nn.Sequential(
            DepthConvBlock(channel, 320),
            DepthConvBlock(320, 320),
            Upsample(320, 320),
            nn.Conv2d(320, ch_emd, kernel_size=3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class HyperAnalysis(nn.Module):
    def __init__(self, channel: int = 320):
        super().__init__()
        self.reduction = nn.Sequential(
            DepthConvBlock(channel, channel),
            DepthConvBlock(channel, channel // 2),
            ResidualBlockWithStride2(channel // 2, channel // 2),
            ResidualBlockWithStride2(channel // 2, channel // 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.reduction(x)


class HyperSynthesis(nn.Module):
    def __init__(self, channel: int = 320):
        super().__init__()
        self.increase = nn.Sequential(
            ResidualBlockUpsample2(channel // 2, channel // 2),
            ResidualBlockUpsample2(channel // 2, channel // 2),
            DepthConvBlock(channel // 2, channel),
            DepthConvBlock(channel, channel),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.increase(x)


class Adapter(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = (in_ch + out_ch) // 2
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, mid, 3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, out_ch, 3, stride=1, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.branch1(x)


class SpatialContext(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            DepthConvBlock(in_ch, in_ch),
            DepthConvBlock(in_ch, in_ch),
            DepthConvBlock(in_ch, in_ch),
            nn.Conv2d(in_ch, in_ch, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class LRP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(Adapter(in_ch, out_ch))

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class LatentCodec(CompressionModel):
    """DiT-IC 4-step spatial-channel latent codec with LRP."""

    def __init__(
        self,
        ch_emd: int = 32,
        channel: int = 320,
        channel_out: int = 32,
        num_slices: int = 5,
        max_support_slices: int = 5,
        **kwargs,
    ):
        super().__init__()
        M = channel
        self.M = channel
        self.num_slices = num_slices
        self.max_support_slices = max_support_slices

        self.g_a = AnalysisTransform(ch_emd, channel)
        self.g_s = SynthesisTransform(channel, channel_out)
        self.scale = SynthesisTransform2(channel, channel_out)
        self.prompt = SynthesisTransform(channel, 320)
        self.h_a = HyperAnalysis(channel)
        self.h_s = HyperSynthesis(channel)
        self.aux = AuxDecoder(ch_emd, channel)

        context_dim = M * 2
        self.adapter_in = nn.ModuleList(Adapter(in_ch=M, out_ch=context_dim) for _ in range(4))
        self.g_c = SpatialContext(in_ch=context_dim)
        self.adapter_out = nn.ModuleList(Adapter(in_ch=context_dim, out_ch=M * 2) for _ in range(4))
        self.LRP = nn.ModuleList(LRP(in_ch=M * 2, out_ch=M) for _ in range(4))

        self.entropy_bottleneck = EntropyBottleneck(channel // 2)
        self.gaussian_conditional = GaussianConditional(None)
        self.masks: Dict[str, List[Tensor]] = {}

    def update(self, scale_table: Optional[Tensor] = None, force: bool = False, update_quantiles: bool = False) -> bool:
        if scale_table is None:
            scale_table = get_scale_table()
        updated = self.gaussian_conditional.update_scale_table(scale_table, force=force)
        updated |= super().update(force=force, update_quantiles=update_quantiles)
        return updated

    def load_state_dict(self, state_dict, strict: bool = False, assign: bool = False):
        if any(k.startswith("entropy_bottleneck.") for k in state_dict):
            update_registered_buffers(
                self.entropy_bottleneck,
                "entropy_bottleneck",
                ["_quantized_cdf", "_offset", "_cdf_length"],
                state_dict,
                policy="resize",
            )
        if any(k.startswith("gaussian_conditional.") for k in state_dict):
            update_registered_buffers(
                self.gaussian_conditional,
                "gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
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
    def _squeeze_with_mask(latent: Tensor, mask: Tensor) -> Tensor:
        lg = latent.chunk(4, 1)
        mg = mask.chunk(4, 1)
        return lg[0] * mg[0] + lg[1] * mg[1] + lg[2] * mg[2] + lg[3] * mg[3]

    @staticmethod
    def _unsqueeze_with_mask(latent_sq: Tensor, mask: Tensor) -> Tensor:
        mg = mask.chunk(4, 1)
        return torch.cat([latent_sq * m for m in mg], dim=1)

    def _forward_with_mask(self, latent: Tensor, scales: Tensor, means: Tensor, mask: Tensor):
        l_sq = self._squeeze_with_mask(latent, mask)
        s_sq = self._squeeze_with_mask(scales, mask)
        m_sq = self._squeeze_with_mask(means, mask)
        _, y_lik = self.gaussian_conditional(l_sq, s_sq, means=m_sq)
        l_hat = ste_round(l_sq - m_sq) + m_sq
        return self._unsqueeze_with_mask(l_hat, mask), self._unsqueeze_with_mask(y_lik, mask)

    def _scale_with_mask(self, scales_list: List[Tensor], masks: List[Tensor]) -> Tensor:
        return sum(self._unsqueeze_with_mask(self._squeeze_with_mask(s, m), m) for s, m in zip(scales_list, masks))

    def forward(self, latent: Tensor, latent2: Tensor) -> Dict[str, Any]:
        y = self.g_a(latent, latent2)
        z = self.h_a(y)

        _, z_likelihoods = self.entropy_bottleneck(z)
        z_offset = self.entropy_bottleneck._get_medians()
        z_hat = ste_round(z - z_offset) + z_offset

        b, c, h, w = y.shape
        masks = self.get_mask_four_parts(b, c, h, w, device=y.device)

        base = self.h_s(z_hat)
        y_hats: List[Tensor] = []
        y_liks: List[Tensor] = []
        scales_list: List[Tensor] = []

        for i in range(4):
            means_supp, scales_supp = self.adapter_out[i](self.g_c(self.adapter_in[i](base))).chunk(2, 1)
            scales_list.append(scales_supp)
            y_hat_i, y_lik_i = self._forward_with_mask(y, scales_supp, means_supp, masks[i])
            lrp = 0.5 * torch.tanh(self.LRP[i](torch.cat([y_hat_i, base], dim=1)) * masks[i])
            y_hat_i = y_hat_i + lrp
            y_hats.append(y_hat_i)
            y_liks.append(y_lik_i)
            if i < 3:
                base = base * (1 - masks[i]) + y_hat_i

        y_hat = sum(y_hats)
        y_likelihoods = sum(y_liks)
        latent_scales = self._scale_with_mask(scales_list, masks)

        return {
            "mean": self.g_s(y_hat),
            "scale": self.scale(latent_scales),
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            "res": self.aux(y_hat),
            "prompt": self.prompt(y_hat),
        }

    @torch.no_grad()
    def compress(self, latent: Tensor, latent2: Tensor) -> Dict[str, Any]:
        y = self.g_a(latent, latent2)
        z = self.h_a(y)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        encoder = BufferedRansEncoder()
        symbols_list: List[int] = []
        indexes_list: List[int] = []

        b, c, h, w = y.shape
        masks = self.get_mask_four_parts(b, c, h, w, device=y.device)
        base = self.h_s(z_hat)

        for i in range(4):
            means_supp, scales_supp = self.adapter_out[i](self.g_c(self.adapter_in[i](base))).chunk(2, 1)
            l_sq = self._squeeze_with_mask(y, masks[i])
            s_sq = self._squeeze_with_mask(scales_supp, masks[i])
            m_sq = self._squeeze_with_mask(means_supp, masks[i])
            idx = self.gaussian_conditional.build_indexes(s_sq)
            l_q_sq = self.gaussian_conditional.quantize(l_sq, "symbols", m_sq)
            symbols_list.extend(l_q_sq.reshape(-1).tolist())
            indexes_list.extend(idx.reshape(-1).tolist())

            y_hat_i = self._unsqueeze_with_mask(l_q_sq + m_sq, masks[i])
            lrp = 0.5 * torch.tanh(self.LRP[i](torch.cat([y_hat_i, base], dim=1)) * masks[i])
            y_hat_i = y_hat_i + lrp
            if i < 3:
                base = base * (1 - masks[i]) + y_hat_i

        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)
        y_string = encoder.flush()
        return {"strings": [[y_string], z_strings], "shape": z.size()[-2:]}

    @torch.no_grad()
    def decompress(self, strings: List[List[bytes]], shape: Tuple[int, int]):
        y_string = strings[0][0]
        z_strings = strings[1]
        z_hat = self.entropy_bottleneck.decompress(z_strings, shape)

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        decoder = RansDecoder()
        decoder.set_stream(y_string)

        b, c, h, w = z_hat.shape
        masks = self.get_mask_four_parts(b, c * 2, h * 4, w * 4, device=z_hat.device)
        base = self.h_s(z_hat)

        y_hats: List[Tensor] = []
        scales_list: List[Tensor] = []
        for i in range(4):
            means_supp, scales_supp = self.adapter_out[i](self.g_c(self.adapter_in[i](base))).chunk(2, 1)
            scales_list.append(scales_supp)
            s_sq = self._squeeze_with_mask(scales_supp, masks[i])
            m_sq = self._squeeze_with_mask(means_supp, masks[i])
            idx = self.gaussian_conditional.build_indexes(s_sq)
            rv = decoder.decode_stream(idx.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
            rv = torch.tensor(rv, dtype=m_sq.dtype, device=m_sq.device).reshape(s_sq.shape)
            y_hat_i = self._unsqueeze_with_mask(rv + m_sq, masks[i])
            lrp = 0.5 * torch.tanh(self.LRP[i](torch.cat([y_hat_i, base], dim=1)) * masks[i])
            y_hat_i = y_hat_i + lrp
            y_hats.append(y_hat_i)
            if i < 3:
                base = base * (1 - masks[i]) + y_hat_i

        y_hat = sum(y_hats)
        latent_scales = self._scale_with_mask(scales_list, masks)
        return self.g_s(y_hat), self.scale(latent_scales), self.aux(y_hat), self.prompt(y_hat)


class LatentConditionAlignment(nn.Module):
    """Text-free latent-to-condition alignment module for SANA DiT."""

    def __init__(self, in_channels: int = 320, embed_dim: int = 2304, num_tokens: int = 77):
        super().__init__()
        self.num_tokens = num_tokens
        self.fixed_tokens = 48
        self.embed_dim = embed_dim
        self.pattern = nn.Parameter(torch.randn(1, self.num_tokens - self.fixed_tokens, in_channels))
        self.align = nn.Sequential(
            nn.Linear(in_channels, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, latent: Tensor) -> Tensor:
        b = latent.shape[0]
        x = F.adaptive_avg_pool1d(latent.flatten(2), self.fixed_tokens).transpose(1, 2)
        pattern = self.pattern.expand(b, -1, -1)
        return self.align(torch.cat([x, pattern], dim=1))


class AdaptiveNoiseScheduler(nn.Module):
    def __init__(self, mode: str = "scale"):
        super().__init__()
        self.mode = mode

    def forward(self, x: Tensor, scale: Tensor):
        if self.mode == "value":
            a = 2.0
            s = torch.where(x.abs() < a, (0.6 / a) * x.abs() + 0.4, torch.ones_like(x)) - 1.0
            return 0.0, s
        if self.mode == "scale":
            a = 4.0
            s = torch.where(scale.abs() < a, (0.6 / a) * scale.abs() + 0.4, torch.ones_like(scale)) - 1.0
            return 0.0, s
        raise ValueError(f"Unsupported AdaptiveNoiseScheduler mode: {self.mode!r}")


class OneStepDiTScheduler:
    """1-step variance-guided reconstruction scheduler for DiT-IC."""

    def __init__(self, base_scheduler, mode: str = "scale"):
        self.base_scheduler = base_scheduler
        self.mode = mode
        self.adaptor = AdaptiveNoiseScheduler(mode) if "adapt" not in mode else None

    def step(self, model_output: Tensor, scale: Tensor, sample: Tensor) -> Tensor:
        sigma_t = self.base_scheduler.sigmas[0].to(sample.device)
        if self.mode == "epsilon":
            alpha_t, s_t = self.base_scheduler._sigma_to_alpha_sigma_t(sigma_t)
            return (sample - s_t * model_output) / alpha_t
        if self.mode == "sample":
            return model_output
        if self.mode == "flow_prediction":
            return sample - sigma_t * model_output
        shift, mod_scale = self.adaptor(sample, scale)
        adaptive_sigma = sigma_t * (1.0 + mod_scale) + shift
        return sample - adaptive_sigma * model_output
