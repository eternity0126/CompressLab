"""Official DCAE building blocks (CVPR 2025), ported to pure PyTorch without timm/einops.

Reference:
    https://github.com/LabShuHangGU/DCAE/blob/main/models/dcae.py

All module names, parameter names, and tensor shapes are kept 100% identical to the official
``LabShuHangGU/DCAE`` repository so official pretrained checkpoints load with ``strict=True``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from compresslab.core.layers import conv3x3

SCALES_MIN = 0.11
SCALES_MAX = 256
SCALES_LEVELS = 64


def conv1x1(in_ch: int, out_ch: int, stride: int = 1) -> nn.Module:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride)


def conv(in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=kernel_size // 2,
    )


def deconv(in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        output_padding=stride - 1,
        padding=kernel_size // 2,
    )


def get_scale_table(min: float = SCALES_MIN, max: float = SCALES_MAX, levels: int = SCALES_LEVELS) -> Tensor:
    return torch.exp(torch.linspace(math.log(min), math.log(max), levels))


def ste_round(x: Tensor) -> Tensor:
    return torch.round(x) - x.detach() + x


class DropPath(nn.Module):
    """Stochastic depth per sample (pure-PyTorch equivalent of timm.layers.DropPath)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class ResidualBottleneckBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid_ch = min(in_ch, out_ch) // 2
        self.conv1 = conv1x1(in_ch, mid_ch)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(mid_ch, mid_ch)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv3 = conv1x1(mid_ch, out_ch)
        self.skip = conv1x1(in_ch, out_ch) if in_ch != out_ch else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.relu2(out)
        out = self.conv3(out)
        return out + identity


class ResidualBottleneckBlockWithStride(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = conv(in_ch, out_ch, kernel_size=5, stride=2)
        self.res1 = ResidualBottleneckBlock(out_ch, out_ch)
        self.res2 = ResidualBottleneckBlock(out_ch, out_ch)
        self.res3 = ResidualBottleneckBlock(out_ch, out_ch)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv(x)
        out = self.res1(out)
        out = self.res2(out)
        out = self.res3(out)
        return out


class ResidualBottleneckBlockWithUpsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.res1 = ResidualBottleneckBlock(in_ch, in_ch)
        self.res2 = ResidualBottleneckBlock(in_ch, in_ch)
        self.res3 = ResidualBottleneckBlock(in_ch, in_ch)
        self.conv = deconv(in_ch, out_ch, kernel_size=5, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        out = self.res1(x)
        out = self.res2(out)
        out = self.res3(out)
        out = self.conv(out)
        return out


class WMSA(nn.Module):
    """Window Multi-head Self-Attention (matches LabShuHangGU/DCAE exact parameter names)."""

    def __init__(self, input_dim: int, output_dim: int, head_dim: int, window_size: int, type: str):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.head_dim = head_dim
        self.scale = self.head_dim ** -0.5
        self.n_heads = input_dim // head_dim
        self.window_size = window_size
        self.type = type
        self.embedding_layer = nn.Linear(self.input_dim, 3 * self.input_dim, bias=True)

        rel_pos = torch.zeros((2 * window_size - 1) * (2 * window_size - 1), self.n_heads)
        nn.init.trunc_normal_(rel_pos, std=0.02)
        self.relative_position_params = nn.Parameter(
            rel_pos.view(2 * window_size - 1, 2 * window_size - 1, self.n_heads)
            .transpose(1, 2)
            .transpose(0, 1)
            .contiguous()
        )
        self.linear = nn.Linear(self.input_dim, self.output_dim)

    def generate_mask(self, h: int, w: int, p: int, shift: int) -> Tensor:
        attn_mask = torch.zeros(h, w, p, p, p, p, dtype=torch.bool, device=self.relative_position_params.device)
        if self.type == "W":
            return attn_mask

        s = p - shift
        attn_mask[-1, :, :s, :, s:, :] = True
        attn_mask[-1, :, s:, :, :s, :] = True
        attn_mask[:, -1, :, :s, :, s:] = True
        attn_mask[:, -1, :, s:, :, :s] = True
        return attn_mask.reshape(1, 1, h * w, p * p, p * p)

    def relative_embedding(self) -> Tensor:
        ws = self.window_size
        coords = torch.arange(ws, device=self.relative_position_params.device)
        grid_i, grid_j = torch.meshgrid(coords, coords, indexing="ij")
        cord = torch.stack([grid_i.reshape(-1), grid_j.reshape(-1)], dim=-1)  # (ws*ws, 2)
        relation = cord[:, None, :] - cord[None, :, :] + ws - 1
        return self.relative_position_params[:, relation[:, :, 0], relation[:, :, 1]]

    def forward(self, x: Tensor) -> Tensor:
        # x: (B, H, W, C)
        ws = self.window_size
        if self.type != "W":
            x = torch.roll(x, shifts=(-(ws // 2), -(ws // 2)), dims=(1, 2))

        b, h, w, c = x.shape
        h_windows = h // ws
        w_windows = w // ws
        x = x.view(b, h_windows, ws, w_windows, ws, c).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(b, h_windows * w_windows, ws * ws, c)

        qkv = self.embedding_layer(x)  # (B, nw, np, 3*C)
        qkv = qkv.view(b, h_windows * w_windows, ws * ws, 3 * self.n_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 1, 2, 4)  # (3*h, B, nw, np, hd)
        q, k, v = qkv.chunk(3, dim=0)

        sim = torch.einsum("hbwpc,hbwqc->hbwpq", q, k) * self.scale
        sim = sim + self.relative_embedding()[:, None, None, :, :]
        if self.type != "W":
            attn_mask = self.generate_mask(h_windows, w_windows, ws, shift=ws // 2)
            sim = sim.masked_fill(attn_mask, float("-inf"))

        probs = F.softmax(sim, dim=-1)
        output = torch.einsum("hbwij,hbwjc->hbwic", probs, v)  # (h, B, nw, np, hd)
        output = output.permute(1, 2, 3, 0, 4).contiguous().view(b, h_windows * w_windows, ws * ws, c)
        output = self.linear(output)
        output = output.view(b, h_windows, w_windows, ws, ws, self.output_dim)
        output = output.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, self.output_dim)

        if self.type != "W":
            output = torch.roll(output, shifts=(ws // 2, ws // 2), dims=(1, 2))
        return output


class DWConv(nn.Module):
    def __init__(self, dim: int = 768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.dwconv(x)
        return x.permute(0, 2, 3, 1).contiguous()


class ConvolutionalGLU(nn.Module):
    def __init__(self, in_features: int, hidden_features: int = None, out_features: int = None, act_layer=nn.GELU, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        hidden_features = hidden_features // 2
        self.fc1 = nn.Linear(in_features, hidden_features * 2)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, x: Tensor) -> Tensor:
        x, v = self.fc1(x).chunk(2, dim=-1)
        x = self.act(self.dwconv(x)) * v
        return self.fc2(x)


class Scale(nn.Module):
    def __init__(self, dim: int, init_value: float = 1.0, trainable: bool = True):
        super().__init__()
        self.scale = nn.Parameter(init_value * torch.ones(dim), requires_grad=trainable)

    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale


class ResScaleConvolutionGateBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, head_dim: int, window_size: int, drop_path: float, type: str = "W", input_resolution=None):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        assert type in ["W", "SW"]
        self.type = type
        self.ln1 = nn.LayerNorm(input_dim)
        self.msa = WMSA(input_dim, input_dim, head_dim, window_size, self.type)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.ln2 = nn.LayerNorm(input_dim)
        self.mlp = ConvolutionalGLU(input_dim, input_dim * 4)

        self.res_scale_1 = Scale(input_dim, init_value=1.0)
        self.res_scale_2 = Scale(input_dim, init_value=1.0)

    def forward(self, x: Tensor) -> Tensor:
        x = self.res_scale_1(x) + self.drop_path(self.msa(self.ln1(x)))
        x = self.res_scale_2(x) + self.drop_path(self.mlp(self.ln2(x)))
        return x


class SwinBlockWithConvMulti(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, head_dim: int, window_size: int, drop_path: float, block=ResScaleConvolutionGateBlock, block_num: int = 2, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList()
        self.block_num = block_num
        for i in range(block_num):
            ty = "W" if i % 2 == 0 else "SW"
            self.layers.append(block(input_dim, input_dim, head_dim, window_size, drop_path, type=ty))
        self.conv = conv(input_dim, output_dim, 3, 1)
        self.window_size = window_size

    def forward(self, x: Tensor) -> Tensor:
        ws = self.window_size
        orig_h, orig_w = x.size(-2), x.size(-1)
        pad_h = (ws - orig_h % ws) % ws
        pad_w = (ws - orig_w % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h))
        else:
            x_in = x

        trans_x = x_in.permute(0, 2, 3, 1).contiguous()
        for layer in self.layers:
            trans_x = layer(trans_x)
        trans_x = trans_x.permute(0, 3, 1, 2).contiguous()
        trans_x = self.conv(trans_x)

        if pad_h > 0 or pad_w > 0:
            trans_x = trans_x[:, :, :orig_h, :orig_w]
        return trans_x + x


class SpatialAttentionModule(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


class ConvWithDW(nn.Module):
    def __init__(self, input_dim: int = 320, output_dim: int = 320):
        super().__init__()
        self.in_trans = nn.Conv2d(input_dim, output_dim, kernel_size=1, padding=0, stride=1, bias=True)
        self.act1 = nn.GELU()
        self.dw_conv = nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1, stride=1, groups=output_dim, bias=True)
        self.act2 = nn.GELU()
        self.out_trans = nn.Conv2d(output_dim, output_dim, kernel_size=1, padding=0, stride=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        x = self.act1(self.in_trans(x))
        x = self.act2(self.dw_conv(x))
        return self.out_trans(x)


class DenseBlock(nn.Module):
    def __init__(self, dim: int = 320):
        super().__init__()
        self.layer_num = 3
        self.conv_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GELU(),
                    ConvWithDW(dim, dim),
                )
                for _ in range(self.layer_num)
            ]
        )
        self.proj = nn.Conv2d(dim * (self.layer_num + 1), dim, kernel_size=1, padding=0, stride=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        outputs = [x]
        for layer in self.conv_layers:
            outputs.append(layer(outputs[-1]))
        return self.proj(torch.cat(outputs, dim=1))


class MultiScaleAggregation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.s = nn.Conv2d(dim, dim, kernel_size=1, padding=0, stride=1, bias=True)
        self.spatial_atte = SpatialAttentionModule()
        self.dense = DenseBlock(dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 3, 1, 2).contiguous()
        s = self.s(x)
        s_out = self.dense(s)
        x = s_out * self.spatial_atte(s_out)
        return x.permute(0, 2, 3, 1).contiguous()


class MutiScaleDictionaryCrossAttentionGLU(nn.Module):
    """Multi-scale Dictionary Cross-Attention GLU (official LabShuHangGU/DCAE module)."""

    def __init__(self, input_dim: int, output_dim: int, mlp_rate: int = 4, head_num: int = 20, qkv_bias: bool = True):
        super().__init__()
        dict_dim = 32 * head_num
        self.head_num = head_num

        self.scale = nn.Parameter(torch.ones(head_num, 1, 1))
        self.x_trans = nn.Linear(input_dim, dict_dim, bias=qkv_bias)

        self.ln_scale = nn.LayerNorm(dict_dim)
        self.msa = MultiScaleAggregation(dict_dim)

        self.lnx = nn.LayerNorm(dict_dim)
        self.q_trans = nn.Linear(dict_dim, dict_dim, bias=qkv_bias)
        self.dict_ln = nn.LayerNorm(dict_dim)
        self.k = nn.Linear(dict_dim, dict_dim, bias=qkv_bias)

        self.linear = nn.Linear(dict_dim, dict_dim, bias=qkv_bias)
        self.ln_mlp = nn.LayerNorm(dict_dim)

        self.mlp = ConvolutionalGLU(dict_dim, mlp_rate * dict_dim)
        self.output_trans = nn.Sequential(nn.Linear(dict_dim, output_dim))
        self.softmax = nn.Softmax(dim=-1)

        self.res_scale_1 = Scale(dict_dim, init_value=1.0)
        self.res_scale_2 = Scale(dict_dim, init_value=1.0)
        self.res_scale_3 = Scale(dict_dim, init_value=1.0)

    def forward(self, x: Tensor, dt: Tensor) -> Tensor:
        b, _, h, w = x.size()
        head_dim = 32
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.x_trans(x)
        x = self.msa(self.ln_scale(x)) + self.res_scale_1(x)

        shortcut = x
        x = self.q_trans(self.lnx(x))  # (B, H, W, e*c)
        q = x.permute(0, 3, 1, 2).contiguous().view(b, self.head_num, head_dim, h * w).transpose(2, 3)  # (B, e, H*W, c)

        dt_norm = self.dict_ln(dt)
        k = self.k(dt_norm)
        dict_num = dt_norm.size(1)
        k = k.view(b, dict_num, self.head_num, head_dim).permute(0, 2, 1, 3)  # (B, e, N, c)
        v = dt_norm.view(b, dict_num, self.head_num, head_dim).permute(0, 2, 1, 3)

        sim = torch.einsum("benc,bedc->bend", q, k) * self.scale
        probs = self.softmax(sim)
        output = torch.einsum("bend,bedc->benc", probs, v)  # (B, e, H*W, c)
        output = output.permute(0, 2, 1, 3).contiguous().view(b, h, w, self.head_num * head_dim)

        output = self.linear(output) + self.res_scale_2(shortcut)
        output = self.mlp(self.ln_mlp(output)) + self.res_scale_3(output)
        output = self.output_trans(output)
        return output.permute(0, 3, 1, 2).contiguous()
