"""DiT-IC

Paper: Aligned Diffusion Transformer for Efficient Image Compression (CVPR 2026)
Paper URL: https://arxiv.org/abs/2603.13162
GitHub: https://github.com/Eric-qi/DiT-IC
"""

from __future__ import annotations

import logging
import math
import os
import re
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from compresslab.codec.base import BasicTrainer
from compresslab.codec.generative_image_compression.ditic.layers import (
    LatentCodec,
    LatentConditionAlignment,
    OneStepDiTScheduler,
)
from compresslab.codec.lossy_image_compression.elic.models import ELIC
from compresslab.utils.constant import PRETRAINED_CACHE_DIR


def _filter_vae_lora_modules(model: nn.Module):
    pattern = re.compile(
        r"^decoder\..*(conv1|conv2|conv_in|conv_shortcut|conv_inverted|conv_point|to_k|to_q|to_v|to_out\.0)$"
    )
    supported = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)
    return [n for n, m in model.named_modules() if pattern.match(n) and isinstance(m, supported)]


class DiTIC(BasicTrainer):
    """DiT-IC evaluation trainer (SANA 32x AutoencoderDC + 1-step SanaTransformer2DModel)."""

    def __init__(
        self,
        dit_path: str = "Efficient-Large-Model/Sana_600M_512px_diffusers",
        elic_path: Optional[str] = None,
        use_merge: bool = False,
        use_ema: bool = False,
        dit_mode: str = "scale",
        codec_mode: str = "self_dist",
        timestep: int = 999,
        ch_emd: int = 32,
        channel: int = 320,
        lora_rank_vae: int = 16,
        lora_alpha_vae: int = 16,
        lora_rank_dit: int = 32,
        lora_alpha_dit: int = 32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        from diffusers import AutoencoderDC, DPMSolverMultistepScheduler, SanaTransformer2DModel
        from peft import LoraConfig, get_peft_model

        cache_dir = getattr(self.cfg, "cache_dir", PRETRAINED_CACHE_DIR)
        if elic_path is None:
            elic_path = os.path.join(cache_dir, "DiT-IC", "elic_official.pth")

        self.dit_mode = dit_mode
        self.codec_mode = codec_mode

        # Load SANA AutoencoderDC (32x) & SanaTransformer2DModel
        if use_merge:
            vae_cfg = AutoencoderDC.load_config(dit_path, subfolder="vae", cache_dir=cache_dir)
            self.vae = AutoencoderDC.from_config(vae_cfg)
            dit_cfg = SanaTransformer2DModel.load_config(dit_path, subfolder="transformer", cache_dir=cache_dir)
            self.DiT = SanaTransformer2DModel.from_config(dit_cfg)
        else:
            self.vae = AutoencoderDC.from_pretrained(dit_path, subfolder="vae", cache_dir=cache_dir)
            self.DiT = SanaTransformer2DModel.from_pretrained(dit_path, subfolder="transformer", cache_dir=cache_dir)

        base_sched = DPMSolverMultistepScheduler.from_pretrained(dit_path, subfolder="scheduler", cache_dir=cache_dir)
        base_sched.set_timesteps(1)
        self.sched = OneStepDiTScheduler(base_sched, mode=dit_mode)
        self.register_buffer("timesteps", torch.tensor([timestep], dtype=torch.long))

        # Latent codec & prompter
        self.codec = LatentCodec(ch_emd=ch_emd, channel=channel, channel_out=ch_emd)
        self.prompter = LatentConditionAlignment(in_channels=320, embed_dim=2304, num_tokens=77)

        # Auxiliary ELIC analysis encoder
        elic = ELIC()
        if not use_merge and elic_path and os.path.exists(elic_path):
            logging.info(f"Loading DiT-IC auxiliary ELIC encoder from {elic_path}")
            elic.load_state_dict(torch.load(elic_path, map_location="cpu"))
        self.aux_codec = elic.g_a

        # Load official DiT-IC checkpoint
        ckpt_path = getattr(self.cfg, "ckpt_path", None)
        if use_merge:
            if ckpt_path is not None:
                self._load_merged_ckpt(ckpt_path)
        else:
            vae_lora = LoraConfig(
                r=lora_rank_vae,
                lora_alpha=lora_alpha_vae,
                target_modules=_filter_vae_lora_modules(self.vae),
                bias="none",
                init_lora_weights="gaussian",
            )
            self.vae = get_peft_model(self.vae, vae_lora)

            target_dit = [
                "to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2", "conv_shortcut",
                "conv_out", "proj_in", "proj_out", "ff.net.2", "ff.net.0.proj", "conv_inverted", "conv_point",
            ]
            dit_lora = LoraConfig(
                r=lora_rank_dit,
                lora_alpha=lora_alpha_dit,
                target_modules=target_dit,
                bias="none",
                init_lora_weights="gaussian",
            )
            self.DiT = get_peft_model(self.DiT, dit_lora)

            if ckpt_path is not None:
                self._load_unmerged_ckpt(ckpt_path, use_ema=use_ema)

        self.eval().requires_grad_(False)

    def _load_merged_ckpt(self, ckpt_path: str) -> None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"DiT-IC merged checkpoint not found: {ckpt_path}")
        logging.info(f"Loading DiT-IC merged checkpoint from {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cpu")
        codec_sd = {k[6:]: v for k, v in state_dict.items() if k.startswith("codec.")}
        model_sd = {k: v for k, v in state_dict.items() if not k.startswith("codec.")}
        self.codec.load_state_dict(codec_sd, strict=False)
        self.load_state_dict(model_sd, strict=False)

    def _load_unmerged_ckpt(self, ckpt_path: str, use_ema: bool = False) -> None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"DiT-IC checkpoint not found: {ckpt_path}")
        logging.info(f"Loading DiT-IC checkpoint from {ckpt_path} (use_ema={use_ema})")
        raw = torch.load(ckpt_path, map_location="cpu")
        dit = raw["ema"] if (use_ema and "ema" in raw) else raw.get("model", raw)

        self.codec.load_state_dict(dit["state_dict_codec"], strict=False)

        vae_sd = self.vae.state_dict()
        vae_sd.update(dit["state_dict_vae"])
        self.vae.load_state_dict(vae_sd, strict=False)

        dit_sd = self.DiT.state_dict()
        dit_sd.update(dit["state_dict_DiT"])
        self.DiT.load_state_dict(dit_sd, strict=False)

        self.prompter.load_state_dict(dit["state_dict_prompter"], strict=True)

    def _denoise_and_decode(
        self,
        lq_mean_hat: torch.Tensor,
        lq_log_scale_hat: torch.Tensor,
        res: torch.Tensor,
        prompt: torch.Tensor,
    ) -> torch.Tensor:
        lq_log_scale_hat = torch.clamp(lq_log_scale_hat, -30.0, 20.0)
        lq_scale_hat = torch.exp(0.5 * lq_log_scale_hat)
        lq_latent_hat = lq_mean_hat

        pos_caption_enc = self.prompter(prompt).to(lq_latent_hat.device)
        t = self.sched.base_scheduler.timesteps.to(lq_latent_hat.device)
        timestep = t.expand(lq_latent_hat.shape[0]) * self.DiT.config.timestep_scale

        model_pred = self.DiT(
            lq_latent_hat,
            encoder_hidden_states=pos_caption_enc,
            timestep=timestep,
            return_dict=False,
        )[0]
        x_denoised = self.sched.step(model_pred, lq_scale_hat, lq_latent_hat) + res
        return self.vae.decode(x_denoised / self.vae.config.scaling_factor, return_dict=False)[0].clamp(-1.0, 1.0)

    def on_test_start(self):
        if self.cfg.test.mode == "compress":
            self.codec.update(force=True)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x, filename, dataset = batch["image"], batch["filename"][0], batch["dataset"][0]
        model_name = self.cfg.name
        level = self.cfg.run_id
        ori_h, ori_w = x.shape[2:]

        # Official DiT-IC preprocessing: normalize to [-1, 1] and reflect-pad to multiple of 256
        x_norm = x * 2.0 - 1.0
        pad_h = math.ceil(ori_h / 256) * 256 - ori_h
        pad_w = math.ceil(ori_w / 256) * 256 - ori_w
        x_padded = F.pad(x_norm, pad=(0, pad_w, 0, pad_h), mode="reflect")

        if self.cfg.test.mode == "forward":
            with self.timer("forward", dataset=dataset, name=model_name, level=level):
                latent2 = self.aux_codec((x_padded + 1.0) * 0.5)
                lq_latent = self.vae.encode(x_padded).latent * self.vae.config.scaling_factor
                out = self.codec(lq_latent, latent2)
                x_hat = self._denoise_and_decode(out["mean"], out["scale"], out["res"], out["prompt"])
            x_hat = (x_hat[:, :, :ori_h, :ori_w] * 0.5 + 0.5).clamp(0.0, 1.0)
            metrics = self.metrics_evaluator.evaluate(
                x, x_hat, likelihoods=out["likelihoods"], metrics=self.cfg.test.metrics
            )
        else:
            with self.timer("compress", dataset=dataset, name=model_name, level=level):
                latent2 = self.aux_codec((x_padded + 1.0) * 0.5)
                lq_latent = self.vae.encode(x_padded).latent * self.vae.config.scaling_factor
                out_comp = self.codec.compress(lq_latent, latent2)
                if self.cfg.test.save_bitstream:
                    self.write_bitstream(f"{dataset}/{level}/{filename}", **out_comp)

            with self.timer("decompress", dataset=dataset, name=model_name, level=level):
                if self.cfg.test.save_bitstream:
                    out_comp = self.read_bitstream(f"{dataset}/{level}/{filename}")
                mean_hat, log_scale_hat, res, prompt = self.codec.decompress(out_comp["strings"], out_comp["shape"])
                x_hat = self._denoise_and_decode(mean_hat, log_scale_hat, res, prompt)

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
