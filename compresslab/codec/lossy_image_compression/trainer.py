import logging
import os
from typing import Any, Dict, Type

import torch

from compresslab.core.entropy_models import EntropyBottleneck
from compresslab.core.models import CompressionModel
from compresslab.codec.base import BasicTrainer
from compresslab.codec.base.utils import pad_to_multiple, unpad
from compresslab.loss import get_losses
from compresslab.utils.config import format_loss_level


class ImageCodecTrainer(BasicTrainer):
    """Single-model trainer for end-to-end lossy image compression."""

    def __init__(
        self,
        model_class: Type[CompressionModel],
        params: Dict[str, Any],
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.losses = get_losses(self.cfg.loss)
        self._weights_loaded = False

        if self.cfg.pretrained.enabled and self.cfg.pretrained.source == "compressai":
            from compresslab.codec.lossy_image_compression.compressai_impl.pretrained import (
                get_compressai_pretrained_params,
                load_compressai_pretrained_state_dict,
            )

            quality = self.cfg.pretrained.quality
            metric = self.cfg.pretrained.metric
            arch_params = get_compressai_pretrained_params(model_class.__name__, quality)
            self.model: CompressionModel = model_class(**arch_params)
            state_dict = load_compressai_pretrained_state_dict(
                model_key=model_class.__name__,
                quality=quality,
                metric=metric,
                model_dir=os.path.join(self.cfg.cache_dir, "compressai"),
            )
            self.model.load_state_dict(state_dict, strict=True)
            self._weights_loaded = True
        else:
            self.model: CompressionModel = model_class(**params)
            if self.cfg.ckpt_path is not None:
                self._load_external_ckpt(self.cfg.ckpt_path)

    def _load_external_ckpt(self, ckpt_path: str) -> None:
        """Load weights from either a Lightning ``.ckpt`` or a raw PyTorch ``.pth`` file."""
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        logging.info(f"Loading model checkpoint from {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif isinstance(ckpt, dict) and "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt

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
        x = batch["image"]
        out = self.model(x)

        total_loss = x.new_zeros(())
        log_payload: Dict[str, Any] = {}
        for loss_fn in self.losses:
            loss_val = loss_fn(out, x, global_step=self.global_step)
            total_loss = total_loss + loss_val
            log_payload[f"loss/{loss_fn.name}"] = loss_val.detach()

        log_payload["loss"] = total_loss.detach()
        self.bar_metrics(log_payload)
        self.log_train_metrics(log_payload, model_name=self.cfg.run_id)

        optimizer = self.optimizers()
        if optimizer is not None:
            self.log_train_monitor({"lr": optimizer.param_groups[0]["lr"]})

        return total_loss

    def on_validation_start(self):
        for module in self.model.modules():
            if isinstance(module, EntropyBottleneck):
                module._update_quantiles()

    def validation_step(self, batch, batch_idx):
        x = batch["image"]
        multiple = getattr(self.model, "downsampling_factor", 64)
        x_padded, padding = pad_to_multiple(x, multiple)

        out = self.model(x_padded)
        x_hat = unpad(out["x_hat"], padding)

        metrics = self.metrics_evaluator.evaluate(
            x,
            x_hat,
            metrics=["psnr", "ms_ssim"],
            likelihoods=out["likelihoods"],
        )
        self.log_val_metrics(metrics.to_log_dict(), model_name=self.cfg.run_id)

    def on_test_start(self):
        self.model_type = (
            self.cfg.pretrained.metric.replace("-", "_")
            if self.cfg.pretrained.enabled
            else None
        )

        if self.cfg.test.mode == "compress":
            if self.cfg.pretrained.enabled:
                self.model.update(force=False)
            else:
                self.model.update(force=True, update_quantiles=True)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x, filename, dataset = batch["image"], batch["filename"][0], batch["dataset"][0]
        model_name = (
            f"{self.cfg.name}_{self.model_type}"
            if self.model_type is not None
            else self.cfg.name
        )
        level = (
            f"q{self.cfg.pretrained.quality}"
            if self.cfg.pretrained.enabled
            else format_loss_level(self.cfg.loss)
        )
        save_subdir = f"{dataset}/{level}"

        multiple = getattr(self.model, "downsampling_factor", 64)
        x_padded, padding = pad_to_multiple(x, multiple)

        if self.cfg.test.mode == "forward":
            with self.timer("forward", dataset=dataset, name=model_name, level=level):
                out_forward = self.model(x_padded)
            x_hat = unpad(out_forward["x_hat"], padding)
            metrics = self.metrics_evaluator.evaluate(
                x,
                x_hat,
                likelihoods=out_forward["likelihoods"],
                metrics=self.cfg.test.metrics,
            )
        else:
            with self.timer("compress", dataset=dataset, name=model_name, level=level):
                out_compress = self.model.compress(x_padded)
                if self.cfg.test.save_bitstream:
                    self.write_bitstream(f"{save_subdir}/{filename}", **out_compress)

            with self.timer("decompress", dataset=dataset, name=model_name, level=level):
                if self.cfg.test.save_bitstream:
                    out_compress = self.read_bitstream(f"{save_subdir}/{filename}")
                out_decompress = self.model.decompress(**out_compress)

            x_hat = unpad(out_decompress["x_hat"], padding)
            metrics = self.metrics_evaluator.evaluate(
                x,
                x_hat,
                strings=out_compress["strings"],
                metrics=self.cfg.test.metrics,
            )
        self.metrics_evaluator.update_distribution(
            x,
            x_hat,
            dataset=dataset,
            name=model_name,
            level=level,
            metrics=self.cfg.test.metrics,
        )
        self.log_test_metrics(
            metrics.to_log_dict(include=self.cfg.test.metrics),
            dataset=dataset,
            name=model_name,
            level=level,
        )

        if self.cfg.test.save_recon:
            psnr_str = f"_{metrics.psnr:.2f}" if metrics.psnr is not None else ""
            ssim_str = f"_{metrics.ms_ssim:.4f}" if metrics.ms_ssim is not None else ""
            self.save_recon_imgs(
                x_hat,
                f"{save_subdir}/{filename[:10]}_{metrics.bpp:.4f}{psnr_str}{ssim_str}.png",
            )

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
