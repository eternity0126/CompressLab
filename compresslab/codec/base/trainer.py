import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightning as L
import torch
import torch.nn as nn
from lightning.pytorch.callbacks import Callback
from rich.progress import Progress
from torch import Tensor
from torchvision.utils import save_image

from compresslab.codec.base.metrics import MetricsEvaluator
from compresslab.codec.base.utils import filesize, read_body, write_body
from compresslab.core.entropy_models import EntropyBottleneck, GaussianConditional
from compresslab.core.models import update_registered_buffers
from compresslab.utils.config import ModelRuntimeCfg
from compresslab.utils.logger import MetricsLogger


class _BasicTrainerLifecycleCallback(Callback):
    """Standard Lightning callback managing progress handle, MetricsLogger, and FID/KID finalization."""

    def on_validation_start(self, trainer: L.Trainer, pl_module: "BasicTrainer") -> None:
        pl_module.progress = getattr(trainer.progress_bar_callback, "progress", None)

    def on_test_start(self, trainer: L.Trainer, pl_module: "BasicTrainer") -> None:
        pl_module.metrics_logger = MetricsLogger(save_dir=trainer.default_root_dir)
        pl_module.progress = getattr(trainer.progress_bar_callback, "progress", None)

    def on_test_end(self, trainer: L.Trainer, pl_module: "BasicTrainer") -> None:
        dist_results = pl_module.metrics_evaluator.compute_distribution(reset=True)
        for (dataset, name, level), scores in dist_results.items():
            pl_module.metrics_logger.log_without_avg(dataset, name, level, scores)
        pl_module.metrics_logger.save()


class BasicTrainer(L.LightningModule):
    """
    A trainer class inherits from PyTorch Lightning's LightningModule.
    """
    def __init__(self, cfg: ModelRuntimeCfg):
        super().__init__()
        
        self.cfg = cfg
        
        # image metrics evaluator (lazy-loaded)
        self.metrics_evaluator = MetricsEvaluator()
        
        self.metrics_logger: Optional[MetricsLogger] = None  # initialized in on_test_start
        self.progress: Optional[Progress] = None

    def configure_callbacks(self):
        return [_BasicTrainerLifecycleCallback()]
        
    def bar_metrics(self, metrics: Dict[str, Any]):
        """
        Log metrics to the progress bar.
        """
        self.log_dict(
            {f"{k}": v for k, v in metrics.items()},
            prog_bar=True, on_step=True, on_epoch=False, 
            logger=False, sync_dist=False, rank_zero_only=True
        )
        
    def log_train_metrics(self, metrics: Dict[str, Any], model_name: str = None,): 
        if model_name is None:
            model_name = self.__class__.__name__
        self.log_dict(
            {f"train/{model_name}.{k}": v for k, v in metrics.items()},
            on_step=True, on_epoch=False, logger=True, 
            sync_dist=False, rank_zero_only=True
        )

    def log_val_metrics(self, metrics: Dict[str, Any], model_name: str = None):
        if model_name is None:
            model_name = self.__class__.__name__
        self.log_dict(
            {f"val/{model_name}.{k}": v for k, v in metrics.items()},
            on_step=False, on_epoch=True, logger=True, sync_dist=True
        )

    def log_test_metrics(
        self,
        metrics: Dict[str, Any] = None,
        metrics_update: Dict[str, Any] = None,
        dataset: str = "",
        name: str = None,
        level: str = "",
    ):
        if not hasattr(self, "metrics_logger"):
            raise ValueError(
                "The `metrics_logger` is not initialized. Please make sure `on_test_start` is called before logging test metrics."
            )
        if name is None:
            name = getattr(self.cfg, "name", None) or self.__class__.__name__
        if metrics is not None:
            self.metrics_logger.log(dataset, name, level, metrics)
        if metrics_update is not None:
            self.metrics_logger.log_without_avg(dataset, name, level, metrics_update)
                
    def log_train_monitor(self, monitor: Dict[str, Any]):
        """Log the training monitor metrics, such as learning rate.
        """
        self.log_dict(
            {f"train_monitor/{k}": v for k, v in monitor.items()},
            on_step=False, on_epoch=True, logger=True, 
            sync_dist=True, rank_zero_only=True
        )
        
    def log_images(self, tag: str, images: Tensor):
        """Log images to TensorBoard.
        Args:
            images (Tensor): The images to be logged. The shape is (N, C, H, W) and the value is in [0, 1].
        """
        self.logger.experiment.add_images(
            tag=tag,
            img_tensor=images,
            global_step=self.global_step,
            dataformats="NCHW"
        )
        
    def timer(
        self,
        metric_name: str,
        dataset: str = "",
        name: str = None,
        level: str = "",
        unit: str = "ms",
    ):
        if name is None:
            name = getattr(self.cfg, "name", None) or self.__class__.__name__
        return self.metrics_logger.timer(
            dataset,
            name,
            level,
            metric_name,
            cuda_sync=(self.device != torch.device("cpu")),
            unit=unit,
        )

    def on_train_batch_end(self, output, batch, batch_idx):
        """
        There are some operations can be implemented here:
        - Save the checkpoint of the model trained on mse-loss.
        - Switch to fine-tune the model on ms-ssim-loss after a certain number of steps.
        - Adjust the learning rate or other hyperparameters if needed.
        - Multi stage training (Loss function modification).
        """
        pass

    def training_step(self, batch, batch_idx):
        raise NotImplementedError("Please implement the `training_step` method in your trainer class.")

    def validation_step(self, batch, batch_idx):
        if self.trainer.local_rank == 0:
            logging.warning("The `validation_step` method is not implemented. Please implement it in your trainer class if you want to use validation.")
        
    def test_step(self, batch, batch_idx, dataloader_idx=0):
        raise NotImplementedError("Please implement the `test_step` method in your trainer class.")
    
    def configure_optimizers(self):
        raise NotImplementedError("Please implement the `configure_optimizers` method in your trainer class.")

    def write_bitstream(self, filename: str, strings: List[List[bytes]], shape: Tuple[int, int]) -> float:
        """Write the bitstream to a binary file and return the size in bits.

        Args:
            filename (str): The name of the file to save the bitstream.
            strings (List[List[bytes]]): The list of byte strings to be written. It's same with the format in `CompressAI`.
            shape (Tuple[int, int]): The shape of the latent representation. It's same with the format in `CompressAI`.

        Returns:
            float: The size of the bitstream in bits.
        """
        if not filename.endswith(".bin"):
            filename += ".bin"
        bin_path = os.path.join(
            self.trainer.default_root_dir,
            "bitstreams", filename
        )
        os.makedirs(os.path.dirname(bin_path), exist_ok=True)
        with Path(bin_path).open("wb") as f:
            write_body(f, shape, strings)
        size = filesize(bin_path)
        return float(size) * 8
                
    def read_bitstream(self, filename: str):
        """Read the bitstream from a binary file.
        Args:
            filename (str): The name of the file to read the bitstream.
        Returns:
            Tuple[List[List[bytes]], Tuple[int, int]]: The list of byte strings and the shape of the latent representation.
        """
        if not filename.endswith(".bin"):
            filename += ".bin"
        bin_path = os.path.join(
            self.trainer.default_root_dir,
            "bitstreams", filename
        )
        with Path(bin_path).open("rb") as f:
            return read_body(f)
    
    def save_recon_imgs(self, imgs: Tensor, filename: str):
        """Save the reconstructed images to a file.

        Args:
            imgs (Tensor): The images to be saved. The shape is (N, C, H, W) and the value is in [0, 1].
            filename (str): The name of the file to save the images.
        """
        if not filename.endswith(".png"):
            filename += ".png"
        img_path = os.path.join(
            self.trainer.default_root_dir, 
            "recon_imgs",
            filename
        )
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        save_image(imgs, img_path)
        
    
    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state_keys = state_dict.keys()
        for name, module in self.named_modules():
            prefix = f"{name}." if name else ""
            if prefix and not any(x.startswith(prefix) for x in state_keys):
                continue

            if isinstance(module, EntropyBottleneck):
                update_registered_buffers(
                    module,
                    name,
                    ["_quantized_cdf", "_offset", "_cdf_length"],
                    state_dict,
                    policy="resize",
                )

            if isinstance(module, GaussianConditional):
                update_registered_buffers(
                    module,
                    name,
                    ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                    state_dict,
                    policy="resize",
                )

        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)
