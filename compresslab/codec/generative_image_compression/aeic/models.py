"""AEIC (AEIC-ME & AEIC-SE)

Paper: Ultra-Low Bitrate Perceptual Image Compression with Shallow Encoder (CVPR 2026)
Paper URL: https://arxiv.org/abs/2512.12229
GitHub: https://github.com/LuizScarlet/AEIC
"""

from __future__ import annotations

import logging
import math
import os
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from compresslab.codec.base import BasicTrainer
from compresslab.codec.generative_image_compression.aeic.custom_forward import (
    MyCrossAttnDownBlock2D_SD_forward,
    MyCrossAttnUpBlock2D_SD_forward,
    MyDownBlock2D_SD_forward,
    MyResnetBlock2D_SD_forward,
    MyTransformer2DModel_SD_forward,
    MyUNet2DConditionModel_SD_forward,
    MyUNetMidBlock2DCrossAttn_SD_forward,
    MyUpBlock2D_SD_forward,
    MyVAEDecoder_SD_forward,
    clean_lora_wrappers,
    merge_peft_lora_layers,
    my_lora_fwd,
)
from compresslab.codec.generative_image_compression.aeic.layers import PixelCodec
from compresslab.codec.generative_image_compression.stablecodec.utils.tile import VAEHook
from compresslab.utils.constant import PRETRAINED_CACHE_DIR


class AEIC(BasicTrainer):
    """AEIC evaluation trainer supporting both ``AEIC-ME`` (moderate encoder) and ``AEIC-SE`` (shallow encoder)."""

    def __init__(
        self,
        codec_type: str = "AEIC-ME",
        sd_path: str = "stabilityai/sd-turbo",
        vae_decoder_path: Optional[str] = None,
        lora_rank_unet: int = 32,
        merge_lora: bool = True,
        use_tiled_unet: bool = True,
        use_tiled_vae: bool = True,
        latent_tiled_size: Optional[int] = None,
        latent_tiled_overlap: Optional[int] = None,
        vae_decoder_tiled_size: int = 160,
        **kwargs,
    ):
        super().__init__(**kwargs)
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from diffusers.models.attention import BasicTransformerBlock
        from diffusers.models.autoencoders.vae import Decoder
        from diffusers.models.resnet import ResnetBlock2D
        from diffusers.models.transformer_2d import Transformer2DModel
        from diffusers.models.unet_2d_blocks import (
            CrossAttnDownBlock2D,
            CrossAttnUpBlock2D,
            DownBlock2D,
            UNetMidBlock2DCrossAttn,
            UpBlock2D,
        )
        from peft import LoraConfig

        self.codec_type = codec_type
        cache_dir = getattr(self.cfg, "cache_dir", PRETRAINED_CACHE_DIR)
        if vae_decoder_path is None:
            vae_decoder_path = os.path.join(cache_dir, "AEIC", "halfDecoder.ckpt")

        if latent_tiled_size is None:
            latent_tiled_size = 96 if codec_type == "AEIC-ME" else 192
        if latent_tiled_overlap is None:
            latent_tiled_overlap = 32 if codec_type == "AEIC-ME" else 64

        self.forbid_tiled_unet = not use_tiled_unet
        self.latent_tiled_size = latent_tiled_size
        self.latent_tiled_overlap = latent_tiled_overlap

        # Load SD-Turbo VAE & UNet
        self.vae = AutoencoderKL.from_pretrained(sd_path, subfolder="vae", cache_dir=cache_dir)
        self.unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet", cache_dir=cache_dir)

        # Prune VAE decoder to official half-decoder
        decoder = Decoder(
            in_channels=4,
            out_channels=3,
            up_block_types=["UpDecoderBlock2D" for _ in range(4)],
            block_out_channels=[64, 128, 256, 256],
            layers_per_block=2,
            norm_num_groups=32,
            act_fn="silu",
            norm_type="group",
            mid_block_add_attention=True,
        )
        if os.path.exists(vae_decoder_path):
            logging.info(f"Loading AEIC half-VAE decoder from {vae_decoder_path}")
            ckpt_half = torch.load(vae_decoder_path, map_location="cpu", weights_only=False)
            raw_sd = ckpt_half["state_dict"] if isinstance(ckpt_half, dict) and "state_dict" in ckpt_half else ckpt_half
            decoder_ckpt = {k.replace("decoder.", ""): v for k, v in raw_sd.items() if "decoder" in k}
            decoder.load_state_dict(decoder_ckpt, strict=True)
        else:
            logging.warning(f"AEIC half-VAE decoder checkpoint not found at {vae_decoder_path}; using random init.")
        self.vae.decoder = decoder
        self.vae.decoder.forward = types.MethodType(MyVAEDecoder_SD_forward, self.vae.decoder)
        del self.vae.encoder, self.vae.quant_conv, self.vae.post_quant_conv

        # Prune UNet (remove time embeddings and cross-attention)
        for module in self.unet.modules():
            if isinstance(module, ResnetBlock2D) and hasattr(module, "time_emb_proj"):
                del module.time_emb_proj
            if isinstance(module, BasicTransformerBlock):
                if hasattr(module, "attn2"):
                    del module.attn2
                if hasattr(module, "norm2"):
                    del module.norm2
            if isinstance(module, (nn.Dropout, nn.SiLU)):
                module.inplace = True
        if hasattr(self.unet, "time_embedding"):
            del self.unet.time_embedding
        if hasattr(self.unet, "time_proj"):
            del self.unet.time_proj

        for module in self.unet.modules():
            if isinstance(module, CrossAttnDownBlock2D):
                module.forward = types.MethodType(MyCrossAttnDownBlock2D_SD_forward, module)
            elif isinstance(module, DownBlock2D):
                module.forward = types.MethodType(MyDownBlock2D_SD_forward, module)
            elif isinstance(module, UNetMidBlock2DCrossAttn):
                module.forward = types.MethodType(MyUNetMidBlock2DCrossAttn_SD_forward, module)
            elif isinstance(module, UpBlock2D):
                module.forward = types.MethodType(MyUpBlock2D_SD_forward, module)
            elif isinstance(module, CrossAttnUpBlock2D):
                module.forward = types.MethodType(MyCrossAttnUpBlock2D_SD_forward, module)
            elif isinstance(module, ResnetBlock2D):
                module.forward = types.MethodType(MyResnetBlock2D_SD_forward, module)
            elif isinstance(module, Transformer2DModel):
                module.forward = types.MethodType(MyTransformer2DModel_SD_forward, module)
        self.unet.forward = types.MethodType(MyUNet2DConditionModel_SD_forward, self.unet)

        # Adapt conv_in / conv_out channels (320 -> 320, 320 -> 256, 256 -> 256)
        conv_in = nn.Conv2d(320, 320, kernel_size=3, stride=1, padding=1)
        conv_in.weight.data = self.unet.conv_in.weight.data.repeat(1, 80, 1, 1) / 80
        conv_in.bias.data = self.unet.conv_in.bias.data
        self.unet.conv_in = conv_in

        conv_out = nn.Conv2d(320, 256, kernel_size=3, stride=1, padding=1)
        conv_out.weight.data = self.unet.conv_out.weight.data.repeat(64, 1, 1, 1) / 64
        conv_out.bias.data = self.unet.conv_out.bias.data.repeat(64)
        self.unet.conv_out = conv_out

        dec_conv_in = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        dec_conv_in.weight.data = self.vae.decoder.conv_in.weight.data.repeat(1, 64, 1, 1) / 64
        dec_conv_in.bias.data = self.vae.decoder.conv_in.bias.data
        self.vae.decoder.conv_in = dec_conv_in

        if use_tiled_vae:
            if not hasattr(self.vae.decoder, "original_forward"):
                setattr(self.vae.decoder, "original_forward", self.vae.decoder.forward)
            self.vae.decoder.forward = VAEHook(
                self.vae.decoder,
                vae_decoder_tiled_size,
                is_decoder=True,
                fast_decoder=False,
                fast_encoder=False,
                color_fix=False,
                to_gpu=True,
            )

        # Attach UNet LoRA
        target_modules_unet = [
            "to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2", "conv_shortcut",
            "proj_in", "proj_out", "ff.net.2", "ff.net.0.proj",
        ]
        self.unet.add_adapter(
            LoraConfig(r=lora_rank_unet, init_lora_weights="gaussian", target_modules=target_modules_unet),
            adapter_name="default",
        )
        for name, module in self.unet.named_modules():
            if hasattr(module, "base_layer"):
                module.forward = my_lora_fwd.__get__(module, module.__class__)

        # PixelCodec (AEIC-ME or AEIC-SE)
        self.codec = PixelCodec(codec_type=codec_type)

        # Load official AEIC checkpoint if provided
        ckpt_path = getattr(self.cfg, "ckpt_path", None)
        if ckpt_path is not None:
            self.load_aeic_state_dict(ckpt_path, merge_lora=merge_lora)

        self.unet.eval().requires_grad_(False)
        self.vae.eval().requires_grad_(False)
        self.codec.eval().requires_grad_(False)

    def load_aeic_state_dict(self, ckpt_path: str, merge_lora: bool = True) -> None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"AEIC checkpoint not found: {ckpt_path}")
        logging.info(f"Loading AEIC ({self.codec_type}) checkpoint from {ckpt_path}")
        pretrained = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # Load PixelCodec weights
        self.codec.load_state_dict(pretrained["state_dict_codec"], strict=True)

        # Load UNet LoRA + conv_in / conv_out weights (supports both AEIC-ME and AEIC-SE student keys)
        unet_sd = self.unet.state_dict()
        src_unet = pretrained["state_dict_unet"]
        for k in list(unet_sd.keys()):
            if "lora" in k or "conv_in" in k or "conv_out" in k:
                if k in src_unet:
                    unet_sd[k] = src_unet[k]
                else:
                    if "default" in k:
                        alt = k.replace("default", "student_unet_lora")
                    elif "conv_in" in k:
                        alt = k.replace("conv_in", "student_conv_in")
                    elif "conv_out" in k:
                        alt = k.replace("conv_out", "student_conv_out")
                    else:
                        raise KeyError(f"Expected UNet key '{k}' not found in AEIC checkpoint.")
                    if alt not in src_unet:
                        raise KeyError(f"Expected UNet key '{k}' or '{alt}' not found in AEIC checkpoint.")
                    unet_sd[k] = src_unet[alt]
        self.unet.load_state_dict(unet_sd, strict=True)

        if merge_lora:
            merge_peft_lora_layers(self.unet, adapter_name="default")
            clean_lora_wrappers(self.unet)

    def _gaussian_weights(self, tile_width: int, tile_height: int) -> torch.Tensor:
        var = 0.01
        mid_x = (tile_width - 1) / 2.0
        x_probs = [math.exp(-((x - mid_x) ** 2) / (tile_width ** 2 * 2 * var)) / math.sqrt(2 * math.pi * var) for x in range(tile_width)]
        mid_y = tile_height / 2.0
        y_probs = [math.exp(-((y - mid_y) ** 2) / (tile_height ** 2 * 2 * var)) / math.sqrt(2 * math.pi * var) for y in range(tile_height)]
        weights = torch.tensor([[y * x for x in x_probs] for y in y_probs], dtype=torch.float32)
        return weights.unsqueeze(0).unsqueeze(0)

    @torch.inference_mode()
    def inference_unet(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        tile_size, tile_overlap = self.latent_tiled_size, self.latent_tiled_overlap
        if h * w <= tile_size * tile_size or self.forbid_tiled_unet:
            return self.unet(x)

        tile_size = min(tile_size, min(h, w))
        tile_weights = self._gaussian_weights(tile_size, tile_size).to(x.device, dtype=x.dtype)

        grid_rows = max(1, math.ceil((w - tile_overlap) / (tile_size - tile_overlap)))
        grid_cols = max(1, math.ceil((h - tile_overlap) / (tile_size - tile_overlap)))

        noise_pred = torch.zeros((x.shape[0], 256, h, w), device=x.device, dtype=x.dtype)
        contributors = torch.zeros((1, 1, h, w), device=x.device, dtype=x.dtype)

        for row in range(grid_rows):
            for col in range(grid_cols):
                ofs_x = w - tile_size if row == grid_rows - 1 else max(row * (tile_size - tile_overlap), 0)
                ofs_y = h - tile_size if col == grid_cols - 1 else max(col * (tile_size - tile_overlap), 0)
                tile = x[:, :, ofs_y : ofs_y + tile_size, ofs_x : ofs_x + tile_size]
                pred = self.unet(tile)
                noise_pred[:, :, ofs_y : ofs_y + tile_size, ofs_x : ofs_x + tile_size] += pred * tile_weights
                contributors[:, :, ofs_y : ofs_y + tile_size, ofs_x : ofs_x + tile_size] += tile_weights

        return noise_pred / contributors

    def on_test_start(self):
        if self.cfg.test.mode == "compress":
            self.codec.update(force=True)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x, filename, dataset = batch["image"], batch["filename"][0], batch["dataset"][0]
        model_name = self.cfg.name
        level = self.cfg.run_id
        ori_h, ori_w = x.shape[2:]

        # Official AEIC preprocessing: normalize to [-1, 1] and reflect-pad to multiple of 64
        x_norm = x * 2.0 - 1.0
        pad_h = math.ceil(ori_h / 64) * 64 - ori_h
        pad_w = math.ceil(ori_w / 64) * 64 - ori_w
        x_padded = F.pad(x_norm, pad=(0, pad_w, 0, pad_h), mode="reflect")

        if self.cfg.test.mode == "forward":
            with self.timer("forward", dataset=dataset, name=model_name, level=level):
                l_T, residual, likelihoods = self.codec.inference(x_padded)
                l_0 = self.inference_unet(l_T) + residual
                x_hat = self.vae.decoder(l_0).clamp(-1.0, 1.0)
            x_hat = (x_hat[:, :, :ori_h, :ori_w] * 0.5 + 0.5).clamp(0.0, 1.0)
            metrics = self.metrics_evaluator.evaluate(x, x_hat, likelihoods=likelihoods, metrics=self.cfg.test.metrics)
        else:
            with self.timer("compress", dataset=dataset, name=model_name, level=level):
                out_comp = self.codec.compress(x_padded)
            with self.timer("decompress", dataset=dataset, name=model_name, level=level):
                l_T, residual = self.codec.decompress(out_comp["strings"], out_comp["shape"])
                l_0 = self.inference_unet(l_T) + residual
                x_hat = self.vae.decoder(l_0).clamp(-1.0, 1.0)
            x_hat = (x_hat[:, :, :ori_h, :ori_w] * 0.5 + 0.5).clamp(0.0, 1.0)
            metrics = self.metrics_evaluator.evaluate(
                x, x_hat, strings=out_comp["strings"], metrics=self.cfg.test.metrics
            )

        self.metrics_evaluator.update_distribution(
            x, x_hat, dataset=dataset, name=model_name, level=level, metrics=self.cfg.test.metrics
        )
        self.log_test_metrics(
            metrics.to_log_dict(include=self.cfg.test.metrics),
            dataset=dataset,
            name=model_name,
            level=level,
        )

        if self.cfg.test.save_recon:
            psnr_str = f"_{metrics.psnr:.2f}" if metrics.psnr is not None else ""
            self.save_recon_imgs(x_hat, f"{dataset}/{level}/{filename[:10]}_{metrics.bpp:.4f}{psnr_str}.png")


class AEIC_ME(AEIC):
    """AEIC-ME (Moderate Encoder) convenience alias."""

    def __init__(self, **kwargs):
        kwargs.setdefault("codec_type", "AEIC-ME")
        super().__init__(**kwargs)


class AEIC_SE(AEIC):
    """AEIC-SE (Shallow Encoder) convenience alias."""

    def __init__(self, **kwargs):
        kwargs.setdefault("codec_type", "AEIC-SE")
        super().__init__(**kwargs)
