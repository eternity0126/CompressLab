import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch import Tensor
from torchvision.transforms import functional as TF

from compresslab.core.entropy_models import EntropyBottleneck
from compresslab.codec.base import BasicTrainer
from compresslab.codec.base.utils import pad_to_multiple, unpad
from compresslab.loss import get_losses
from compresslab.utils.config import format_loss_level


def _iter_video_frames(batch: Dict[str, Any], device: torch.device) -> Iterator[Tensor]:
    """Yield frames ``(1, C, H, W)`` one-by-one from a test batch without holding full video in RAM."""
    if "frames" in batch:
        frames = batch["frames"]  # (1, T, C, H, W)
        for t in range(frames.shape[1]):
            yield frames[:, t].to(device)
        return

    if "frame_paths" in batch:
        # DataLoader default_collate wraps each string in a 1-element tuple/list
        for p in batch["frame_paths"]:
            path = p[0] if isinstance(p, (list, tuple)) else p
            with Image.open(path) as img:
                yield TF.to_tensor(img.convert("RGB")).unsqueeze(0).to(device)
        return

    if "yuv_path" in batch:
        from compresslab.data.rawvideo import RawVideoSequence

        yuv_path = batch["yuv_path"][0] if isinstance(batch["yuv_path"], (list, tuple)) else batch["yuv_path"]
        width = int(batch["width"][0] if isinstance(batch["width"], (list, tuple, Tensor)) else batch["width"])
        height = int(batch["height"][0] if isinstance(batch["height"], (list, tuple, Tensor)) else batch["height"])
        bitdepth = int(batch.get("bitdepth", [8])[0] if isinstance(batch.get("bitdepth", 8), (list, tuple, Tensor)) else batch.get("bitdepth", 8))
        fmt = batch.get("fmt", ["yuv420"])[0] if isinstance(batch.get("fmt", "yuv420"), (list, tuple)) else batch.get("fmt", "yuv420")
        max_frames = int(batch.get("num_frames", [-1])[0] if isinstance(batch.get("num_frames", -1), (list, tuple, Tensor)) else batch.get("num_frames", -1))

        seq = RawVideoSequence.from_file(yuv_path, (width, height), bitdepth=bitdepth, fmt=fmt)
        total = len(seq) if max_frames <= 0 else min(len(seq), max_frames)
        scale = float((1 << bitdepth) - 1)
        for idx in range(total):
            y, u, v = seq[idx]
            # Convert YUV420 to RGB (BT.709) on CPU frame-by-frame
            u_up = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)[:height, :width]
            v_up = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)[:height, :width]
            yf = y.astype(np.float32) / scale
            uf = u_up.astype(np.float32) / scale - 0.5
            vf = v_up.astype(np.float32) / scale - 0.5
            r = np.clip(yf + 1.5748 * vf, 0.0, 1.0)
            g = np.clip(yf - 0.187324 * uf - 0.468124 * vf, 0.0, 1.0)
            b = np.clip(yf + 1.8556 * uf, 0.0, 1.0)
            rgb = np.stack([r, g, b], axis=0)
            yield torch.from_numpy(rgb).unsqueeze(0).to(device)
        return

    raise ValueError(f"Unsupported video test batch keys: {list(batch.keys())}")


class VideoCodecTrainer(BasicTrainer):
    """Single-model trainer for end-to-end neural video compression.

    Supports both training on short clips ``(B, T, C, H, W)`` and streaming
    frame-by-frame evaluation on long 1080p/4K sequences (PNG folders or raw YUV).
    """

    def __init__(
        self,
        model_class: Type[nn.Module],
        params: Dict[str, Any],
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.losses = get_losses(self.cfg.loss)
        self._weights_loaded = False

        # Extract trainer-level GOP control if provided in params
        model_params = dict(params)
        self.intra_period: int = int(model_params.pop("intra_period", 12))

        self.model: nn.Module = model_class(**model_params)
        if self.cfg.ckpt_path is not None:
            self._load_external_ckpt(self.cfg.ckpt_path)

    def _load_external_ckpt(self, ckpt_path: str) -> None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        logging.info(f"Loading video model checkpoint from {ckpt_path}")
        if hasattr(self.model, "load_pretrained_ckpt"):
            self.model.load_pretrained_ckpt(ckpt_path)
            self._weights_loaded = True
            return

        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        cleaned = {}
        for k, v in state_dict.items():
            if k.startswith(("metrics_collector.", "metrics_evaluator.")):
                continue
            if k.startswith("model."):
                k = k[len("model."):]
            elif k.startswith("module."):
                k = k[len("module."):]
            cleaned[k] = v
        self.model.load_state_dict(cleaned, strict=True)
        self._weights_loaded = True

    def training_step(self, batch, batch_idx):
        frames: Tensor = batch["frames"]  # (B, T, C, H, W)
        outputs = self.model(frames, intra_period=self.intra_period)

        total_loss = frames.new_zeros(())
        term_sums: Dict[str, Tensor] = {}
        num_frames = len(outputs)

        for t, out_t in enumerate(outputs):
            target_t = frames[:, t]
            for loss_fn in self.losses:
                val = loss_fn(out_t, target_t, global_step=self.global_step)
                total_loss = total_loss + val
                term_sums[loss_fn.name] = term_sums.get(loss_fn.name, frames.new_zeros(())) + val.detach()

        loss = total_loss / num_frames
        payload: Dict[str, Any] = {"loss": loss.detach()}
        for name, s in term_sums.items():
            payload[f"loss/{name}"] = s / num_frames

        self.bar_metrics(payload)
        self.log_train_metrics(payload, model_name=self.cfg.run_id)
        optimizer = self.optimizers()
        if optimizer is not None:
            self.log_train_monitor({"lr": optimizer.param_groups[0]["lr"]})
        return loss

    def on_validation_start(self):
        for module in self.model.modules():
            if isinstance(module, EntropyBottleneck):
                module._update_quantiles()

    def validation_step(self, batch, batch_idx):
        frames: Tensor = batch["frames"]  # (B, T, C, H, W)
        multiple = getattr(self.model, "downsampling_factor", 64)
        ref_state = None

        total_bpp = 0.0
        total_psnr = 0.0
        total_ssim = 0.0
        num_frames = frames.shape[1]

        for t in range(num_frames):
            x = frames[:, t]
            x_padded, padding = pad_to_multiple(x, multiple)
            is_intra = (t == 0) or (self.intra_period > 0 and t % self.intra_period == 0)
            out_t = (
                self.model.forward_i_frame(x_padded)
                if is_intra
                else self.model.forward_p_frame(x_padded, ref_state)
            )
            ref_state = out_t["ref_state"]
            x_hat = unpad(out_t["x_hat"], padding)

            m = self.metrics_evaluator.evaluate(
                x, x_hat, metrics=["psnr", "ms_ssim"], likelihoods=out_t["likelihoods"]
            )
            total_bpp += m.bpp
            total_psnr += m.psnr
            total_ssim += m.ms_ssim

        self.log_val_metrics(
            {
                "bpp": total_bpp / num_frames,
                "psnr": total_psnr / num_frames,
                "ms_ssim": total_ssim / num_frames,
            },
            model_name=self.cfg.run_id,
        )

    def on_test_start(self):
        self.model_type = None
        if self.cfg.test.mode == "compress":
            if hasattr(self.model, "update_for_inference"):
                self.model.update_for_inference()
            elif not self._weights_loaded:
                self.model.update(force=True, update_quantiles=True)
            else:
                self.model.update(force=False)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        dataset = batch["dataset"][0] if isinstance(batch["dataset"], (list, tuple)) else batch["dataset"]
        seq_name = batch["filename"][0] if isinstance(batch["filename"], (list, tuple)) else batch["filename"]
        model_name = (
            f"{self.cfg.name}_{self.model_type}"
            if self.model_type is not None
            else self.cfg.name
        )
        level = self._resolve_level_tag()
        multiple = getattr(self.model, "downsampling_factor", 64)

        enc_ref_state = None
        dec_ref_state = None
        frame_idx = 0

        for x in _iter_video_frames(batch, self.device):
            x_padded, padding = pad_to_multiple(x, multiple)
            is_intra = (frame_idx == 0) or (self.intra_period > 0 and frame_idx % self.intra_period == 0)

            if self.cfg.test.mode == "forward":
                with self.timer("forward", dataset=dataset, name=model_name, level=level):
                    if is_intra:
                        out_fwd = self.model.forward_i_frame(x_padded)
                    else:
                        out_fwd = self.model.forward_p_frame(x_padded, enc_ref_state)
                    enc_ref_state = out_fwd.get("ref_state")

                x_hat = unpad(out_fwd["x_hat"], padding)
                metrics = self.metrics_evaluator.evaluate(
                    x,
                    x_hat,
                    metrics=self.cfg.test.metrics,
                    likelihoods=out_fwd["likelihoods"],
                )
            else:
                with self.timer("compress", dataset=dataset, name=model_name, level=level):
                    if is_intra:
                        out_enc = self.model.compress_i_frame(x_padded)
                    else:
                        out_enc = self.model.compress_p_frame(x_padded, enc_ref_state)
                    enc_ref_state = out_enc.get("ref_state")

                with self.timer("decompress", dataset=dataset, name=model_name, level=level):
                    if is_intra:
                        out_dec = self.model.decompress_i_frame(out_enc)
                    else:
                        out_dec = self.model.decompress_p_frame(out_enc, dec_ref_state)
                    dec_ref_state = out_dec.get("ref_state")

                x_hat = unpad(out_dec["x_hat"], padding)
                metrics = self.metrics_evaluator.evaluate(
                    x,
                    x_hat,
                    metrics=self.cfg.test.metrics,
                    strings=out_enc["strings"],
                )
            self.log_test_metrics(
                metrics.to_log_dict(include=self.cfg.test.metrics),
                dataset=dataset,
                name=model_name,
                level=level,
            )

            if self.cfg.test.save_recon and frame_idx < 5:
                self.save_recon_imgs(
                    x_hat,
                    f"{dataset}/{level}/{seq_name}_f{frame_idx:04d}_{metrics.bpp:.4f}.png",
                )
            frame_idx += 1

    def _resolve_level_tag(self) -> str:
        if "qp_p" in self.cfg.params:
            return f"qp={self.cfg.params['qp_p']}"
        if "qp" in self.cfg.params:
            return f"qp={self.cfg.params['qp']}"
        return format_loss_level(self.cfg.loss)

    def configure_optimizers(self):
        parameters = [
            p
            for n, p in self.model.named_parameters()
            if p.requires_grad and not n.endswith(".quantiles")
        ]
        return getattr(torch.optim, self.cfg.optimizer.key)(
            parameters,
            lr=self.cfg.optimizer.lr,
            **self.cfg.optimizer.params,
        )
