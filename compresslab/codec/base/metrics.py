from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from compresslab.core.transforms.functional import rgb2ycbcr


class MetricsResult(dict):
    """Flexible metric container combining VSCode/Pylance static annotations with dict extensibility.

    Common built-in metrics are statically annotated for IDE autocomplete & Go-to-Definition,
    while any custom metric can be freely stored via standard dict assignment (``res["vmaf"] = ...``).
    """

    # Rate
    bpp: Optional[Union[float, Tensor]]
    # Pixel-level distortion
    mse: Optional[Tensor]
    mae: Optional[Tensor]
    psnr: Optional[Tensor]
    psnr_y: Optional[Tensor]
    psnr_u: Optional[Tensor]
    psnr_v: Optional[Tensor]
    psnr_yuv: Optional[Tensor]
    # Structural similarity
    ssim: Optional[Tensor]
    ms_ssim: Optional[Tensor]
    ms_ssim_db: Optional[Tensor]
    # Full-reference perceptual
    lpips: Optional[Tensor]
    dists: Optional[Tensor]
    # No-reference perceptual (optional, via `pyiqa`)
    niqe: Optional[Tensor]
    musiq: Optional[Tensor]
    clipiqa: Optional[Tensor]
    maniqa: Optional[Tensor]

    def __getattr__(self, key: str) -> Any:
        if key.startswith("_"):
            raise AttributeError(key)
        return self.get(key, None)

    def __setattr__(self, key: str, value: Any) -> None:
        if key.startswith("_"):
            super().__setattr__(key, value)
        else:
            self[key] = value

    def to_log_dict(
        self,
        include: Optional[Sequence[str]] = None,
        exclude: Iterable[str] = (),
    ) -> Dict[str, Union[float, Tensor]]:
        """Return computed (non-None) metrics for logging."""
        excluded = set(exclude)
        if include is not None:
            wanted = {m.lower() for m in include}
            if "lpips_alex" in wanted or "lpips_vgg" in wanted:
                wanted.add("lpips")
            return {
                k: v
                for k, v in self.items()
                if k in wanted and k not in excluded and v is not None
            }
        return {
            k: v
            for k, v in self.items()
            if k not in excluded and v is not None
        }


def _count_bits_in_strings(obj: Any) -> int:
    """Recursively count total bits across arbitrarily nested bytes/bytearray/list/tuple bitstreams."""
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj) * 8
    if isinstance(obj, (list, tuple)):
        return sum(_count_bits_in_strings(item) for item in obj)
    raise TypeError(f"Expected bytes, bytearray, or nested list/tuple thereof, got {type(obj).__name__}.")


class MetricsEvaluator(nn.Module):
    """Config-driven, lazy-loading evaluator for image/video compression metrics.

    Supported per-image metrics:
        - Rate: ``bpp``
        - Distortion: ``mse``, ``mae`` / ``l1``, ``psnr``, ``psnr_y``, ``psnr_u``, ``psnr_v``, ``psnr_yuv``
        - Structural: ``ssim``, ``ms_ssim``, ``ms_ssim_db``
        - Full-reference perceptual: ``lpips`` (``lpips_alex`` / ``lpips_vgg``), ``dists``
        - No-reference perceptual (requires ``pyiqa``): ``niqe``, ``musiq``, ``clipiqa``, ``maniqa``

    Supported dataset-level distribution metrics (accumulated via :meth:`update_distribution`
    and finalized via :meth:`compute_distribution`):
        - ``fid``, ``kid``
    """

    _PYIQA_NR_METRICS = frozenset({"niqe", "musiq", "clipiqa", "maniqa"})

    def __init__(self):
        super().__init__()
        # Kept in plain Python dicts so heavy pretrained backbones are never saved into checkpoints.
        self._metric_cache: Dict[str, Any] = {}
        self._dist_accumulators: Dict[Tuple[str, str, str, str], Any] = {}

    def _get_metric(self, key: str, device: torch.device) -> Any:
        module = self._metric_cache.get(key)
        if module is None:
            if key == "ssim":
                from torchmetrics.image import StructuralSimilarityIndexMeasure

                module = StructuralSimilarityIndexMeasure(data_range=1.0)
            elif key == "ms_ssim":
                from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure

                module = MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0)
            elif key == "lpips_alex":
                from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

                module = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True)
            elif key == "lpips_vgg":
                from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

                module = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True)
            elif key == "dists":
                from torchmetrics.image.dists import DeepImageStructureAndTextureSimilarity

                module = DeepImageStructureAndTextureSimilarity(reduction="mean")
            elif key in self._PYIQA_NR_METRICS:
                try:
                    import pyiqa
                except ImportError as exc:
                    raise ImportError(
                        f"Metric '{key}' requires `pyiqa`. Install it with `pip install pyiqa`."
                    ) from exc
                module = pyiqa.create_metric(key, device=device)
            else:
                raise ValueError(f"Unknown metric key: {key!r}")

            if isinstance(module, nn.Module):
                module.eval()
                for p in module.parameters():
                    p.requires_grad_(False)
            self._metric_cache[key] = module

        if isinstance(module, nn.Module):
            first_tensor = next(module.parameters(), None)
            if first_tensor is None:
                first_tensor = next(module.buffers(), None)
            if first_tensor is not None and first_tensor.device != device:
                module.to(device)
        return module

    def _get_dist_accumulator(self, bucket: Tuple[str, str, str], metric_key: str, device: torch.device):
        full_key = (*bucket, metric_key)
        acc = self._dist_accumulators.get(full_key)
        if acc is None:
            if metric_key == "fid":
                from torchmetrics.image.fid import FrechetInceptionDistance

                acc = FrechetInceptionDistance(normalize=True)
            elif metric_key == "kid":
                from torchmetrics.image.kid import KernelInceptionDistance

                acc = KernelInceptionDistance(normalize=True)
            else:
                raise ValueError(f"Unsupported distribution metric: {metric_key!r}")
            acc.eval()
            for p in acc.parameters():
                p.requires_grad_(False)
            acc.to(device)
            self._dist_accumulators[full_key] = acc
        return acc

    @torch.no_grad()
    def evaluate(
        self,
        imgs: Tensor,
        recons: Tensor,
        metrics: Iterable[str],
        likelihoods: Optional[Dict[str, Tensor]] = None,
        strings: Optional[Any] = None,
    ) -> MetricsResult:
        """Compute requested per-image/per-batch evaluation metrics under ``torch.no_grad()``."""
        req = {m.lower() for m in metrics}
        output = MetricsResult()
        num_pixels = imgs.shape[0] * imgs.shape[2] * imgs.shape[3]

        # 1. Bitrate
        if likelihoods is not None:
            total_bits = sum(
                torch.log(likelihood).sum() / (-math.log(2.0))
                for likelihood in likelihoods.values()
            )
            output.bpp = total_bits / num_pixels
        elif strings is not None:
            output.bpp = _count_bits_in_strings(strings) / num_pixels
        else:
            output.bpp = 0.0

        recons = recons.clamp(0.0, 1.0)

        # 2. Pixel distortion (MSE / PSNR / MAE)
        if "mse" in req or "psnr" in req:
            mse_val = F.mse_loss(recons, imgs)
            if "mse" in req:
                output.mse = mse_val
            if "psnr" in req:
                output.psnr = 10.0 * torch.log10(1.0 / mse_val.clamp(min=1e-10))

        if "mae" in req or "l1" in req:
            output.mae = F.l1_loss(recons, imgs)

        # 3. YUV-PSNR (BT.709, 6:1:1 weighted standard in video/image codecs)
        if req & {"psnr_y", "psnr_u", "psnr_v", "psnr_yuv"}:
            y_gt, u_gt, v_gt = rgb2ycbcr(imgs).chunk(3, dim=-3)
            y_rec, u_rec, v_rec = rgb2ycbcr(recons).chunk(3, dim=-3)
            psnr_y = 10.0 * torch.log10(1.0 / F.mse_loss(y_rec, y_gt).clamp(min=1e-10))
            psnr_u = 10.0 * torch.log10(1.0 / F.mse_loss(u_rec, u_gt).clamp(min=1e-10))
            psnr_v = 10.0 * torch.log10(1.0 / F.mse_loss(v_rec, v_gt).clamp(min=1e-10))
            if "psnr_y" in req:
                output.psnr_y = psnr_y
            if "psnr_u" in req:
                output.psnr_u = psnr_u
            if "psnr_v" in req:
                output.psnr_v = psnr_v
            if "psnr_yuv" in req:
                output.psnr_yuv = (6.0 * psnr_y + psnr_u + psnr_v) / 8.0

        # 4. Structural similarity (SSIM / MS-SSIM / MS-SSIM dB)
        if "ssim" in req:
            ssim_mod = self._get_metric("ssim", imgs.device)
            output.ssim = ssim_mod(recons, imgs)
            ssim_mod.reset()

        if "ms_ssim" in req or "ms_ssim_db" in req:
            ms_ssim_mod = self._get_metric("ms_ssim", imgs.device)
            ms_ssim_val = ms_ssim_mod(recons, imgs)
            ms_ssim_mod.reset()
            output.ms_ssim = ms_ssim_val
            if "ms_ssim_db" in req:
                output.ms_ssim_db = -10.0 * torch.log10((1.0 - ms_ssim_val).clamp(min=1e-10))

        # 5. Full-reference perceptual (LPIPS / DISTS)
        lpips_net: Optional[str] = None
        if "lpips_vgg" in req:
            lpips_net = "vgg"
        elif "lpips" in req or "lpips_alex" in req:
            lpips_net = "alex"

        if lpips_net is not None:
            lpips_mod = self._get_metric(f"lpips_{lpips_net}", imgs.device)
            output.lpips = lpips_mod(recons, imgs)
            lpips_mod.reset()

        if "dists" in req:
            dists_mod = self._get_metric("dists", imgs.device)
            output.dists = dists_mod(recons, imgs)
            dists_mod.reset()

        # 6. No-reference perceptual IQA (NIQE / MUSIQ / CLIPIQA / MANIQA via pyiqa)
        for nr_key in sorted(req & self._PYIQA_NR_METRICS):
            nr_mod = self._get_metric(nr_key, imgs.device)
            output[nr_key] = nr_mod(recons).mean()

        return output

    # Alias for backward compatibility
    forward = evaluate

    @torch.no_grad()
    def update_distribution(
        self,
        imgs: Tensor,
        recons: Tensor,
        dataset: str,
        name: str,
        level: str,
        metrics: Optional[Iterable[str]] = None,
        patch_size: int = 256,
    ) -> None:
        """Accumulate patches for dataset-level distribution metrics (``fid``, ``kid``)."""
        if metrics is None:
            return
        req = {m.lower() for m in metrics} & {"fid", "kid"}
        if not req:
            return

        recons_clamped = recons.clamp(0.0, 1.0)
        bucket = (dataset, name, level)
        real_patches, fake_patches = self._extract_patches(imgs, recons_clamped, patch_size=patch_size)
        if real_patches.shape[0] == 0:
            return

        for m_key in sorted(req):
            acc = self._get_dist_accumulator(bucket, m_key, imgs.device)
            acc.update(real_patches, real=True)
            acc.update(fake_patches, real=False)

    @torch.no_grad()
    def compute_distribution(self, reset: bool = True) -> Dict[Tuple[str, str, str], Dict[str, float]]:
        """Compute accumulated FID / KID per ``(dataset, name, level)`` bucket."""
        results: Dict[Tuple[str, str, str], Dict[str, float]] = {}
        for (dataset, name, level, m_key), acc in self._dist_accumulators.items():
            try:
                val = acc.compute()
                if m_key == "kid" and isinstance(val, tuple):
                    val = val[0]
                score = float(val.item() if isinstance(val, Tensor) else val)
            except Exception:
                score = float("nan")
            results.setdefault((dataset, name, level), {})[m_key] = score

        if reset:
            self.reset_distribution()
        return results

    def reset_distribution(self) -> None:
        for acc in self._dist_accumulators.values():
            acc.reset()
        self._dist_accumulators.clear()

    @staticmethod
    def _extract_patches(
        input_images: Tensor,
        pred: Tensor,
        patch_size: int = 256,
    ) -> Tuple[Tensor, Tensor]:
        h, w = input_images.shape[2], input_images.shape[3]
        if h < patch_size or w < patch_size:
            return input_images, pred

        real_list = [
            F.unfold(input_images, kernel_size=patch_size, stride=patch_size)
            .permute(0, 2, 1)
            .reshape(-1, 3, patch_size, patch_size)
        ]
        fake_list = [
            F.unfold(pred, kernel_size=patch_size, stride=patch_size)
            .permute(0, 2, 1)
            .reshape(-1, 3, patch_size, patch_size)
        ]

        if h >= 1.5 * patch_size and w >= 1.5 * patch_size:
            offset = patch_size // 2
            real_list.append(
                F.unfold(input_images[:, :, offset:, offset:], kernel_size=patch_size, stride=patch_size)
                .permute(0, 2, 1)
                .reshape(-1, 3, patch_size, patch_size)
            )
            fake_list.append(
                F.unfold(pred[:, :, offset:, offset:], kernel_size=patch_size, stride=patch_size)
                .permute(0, 2, 1)
                .reshape(-1, 3, patch_size, patch_size)
            )

        return torch.cat(real_list, dim=0), torch.cat(fake_list, dim=0)
