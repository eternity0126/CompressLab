"""Official CompressAI pretrained model zoo weights and loaders.

URLs and architectures are taken verbatim from InterDigitalInc/CompressAI
(`compressai/zoo/image.py` and `compressai/zoo/pretrained.py`).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from torch import Tensor
from torch.hub import load_state_dict_from_url

from compresslab.utils.constant import PRETRAINED_CACHE_DIR

ROOT_URL = "https://compressai.s3.amazonaws.com/models/v1"

COMPRESSAI_MODEL_URLS: Dict[str, Dict[str, Dict[int, str]]] = {
    "FactorizedPrior": {
        "mse": {
            1: f"{ROOT_URL}/bmshj2018-factorized-prior-1-446d5c7f.pth.tar",
            2: f"{ROOT_URL}/bmshj2018-factorized-prior-2-87279a02.pth.tar",
            3: f"{ROOT_URL}/bmshj2018-factorized-prior-3-5c6f152b.pth.tar",
            4: f"{ROOT_URL}/bmshj2018-factorized-prior-4-1ed4405a.pth.tar",
            5: f"{ROOT_URL}/bmshj2018-factorized-prior-5-866ba797.pth.tar",
            6: f"{ROOT_URL}/bmshj2018-factorized-prior-6-9b02ea3a.pth.tar",
            7: f"{ROOT_URL}/bmshj2018-factorized-prior-7-6dfd6734.pth.tar",
            8: f"{ROOT_URL}/bmshj2018-factorized-prior-8-5232faa3.pth.tar",
        },
        "ms-ssim": {
            1: f"{ROOT_URL}/bmshj2018-factorized-ms-ssim-1-9781d705.pth.tar",
            2: f"{ROOT_URL}/bmshj2018-factorized-ms-ssim-2-4a584386.pth.tar",
            3: f"{ROOT_URL}/bmshj2018-factorized-ms-ssim-3-5352f123.pth.tar",
            4: f"{ROOT_URL}/bmshj2018-factorized-ms-ssim-4-4f91b847.pth.tar",
            5: f"{ROOT_URL}/bmshj2018-factorized-ms-ssim-5-b3a88897.pth.tar",
            6: f"{ROOT_URL}/bmshj2018-factorized-ms-ssim-6-ee028763.pth.tar",
            7: f"{ROOT_URL}/bmshj2018-factorized-ms-ssim-7-8c265a29.pth.tar",
            8: f"{ROOT_URL}/bmshj2018-factorized-ms-ssim-8-8811bd14.pth.tar",
        },
    },
    "ScaleHyperprior": {
        "mse": {
            1: f"{ROOT_URL}/bmshj2018-hyperprior-1-7eb97409.pth.tar",
            2: f"{ROOT_URL}/bmshj2018-hyperprior-2-93677231.pth.tar",
            3: f"{ROOT_URL}/bmshj2018-hyperprior-3-6d87be32.pth.tar",
            4: f"{ROOT_URL}/bmshj2018-hyperprior-4-de1b779c.pth.tar",
            5: f"{ROOT_URL}/bmshj2018-hyperprior-5-f8b614e1.pth.tar",
            6: f"{ROOT_URL}/bmshj2018-hyperprior-6-1ab9c41e.pth.tar",
            7: f"{ROOT_URL}/bmshj2018-hyperprior-7-3804dcbd.pth.tar",
            8: f"{ROOT_URL}/bmshj2018-hyperprior-8-a583f0cf.pth.tar",
        },
        "ms-ssim": {
            1: f"{ROOT_URL}/bmshj2018-hyperprior-ms-ssim-1-5cf249be.pth.tar",
            2: f"{ROOT_URL}/bmshj2018-hyperprior-ms-ssim-2-1ff60d1f.pth.tar",
            3: f"{ROOT_URL}/bmshj2018-hyperprior-ms-ssim-3-92dd7878.pth.tar",
            4: f"{ROOT_URL}/bmshj2018-hyperprior-ms-ssim-4-4377354e.pth.tar",
            5: f"{ROOT_URL}/bmshj2018-hyperprior-ms-ssim-5-c34afc8d.pth.tar",
            6: f"{ROOT_URL}/bmshj2018-hyperprior-ms-ssim-6-3a6d8229.pth.tar",
            7: f"{ROOT_URL}/bmshj2018-hyperprior-ms-ssim-7-8747d3bc.pth.tar",
            8: f"{ROOT_URL}/bmshj2018-hyperprior-ms-ssim-8-cc15b5f3.pth.tar",
        },
    },
    "MeanScaleHyperprior": {
        "mse": {
            1: f"{ROOT_URL}/mbt2018-mean-1-e522738d.pth.tar",
            2: f"{ROOT_URL}/mbt2018-mean-2-e54a039d.pth.tar",
            3: f"{ROOT_URL}/mbt2018-mean-3-723404a8.pth.tar",
            4: f"{ROOT_URL}/mbt2018-mean-4-6dba02a3.pth.tar",
            5: f"{ROOT_URL}/mbt2018-mean-5-d504e8eb.pth.tar",
            6: f"{ROOT_URL}/mbt2018-mean-6-a19628ab.pth.tar",
            7: f"{ROOT_URL}/mbt2018-mean-7-d5d441d1.pth.tar",
            8: f"{ROOT_URL}/mbt2018-mean-8-8089ae3e.pth.tar",
        },
        "ms-ssim": {
            1: f"{ROOT_URL}/mbt2018-mean-ms-ssim-1-5bf9c0b6.pth.tar",
            2: f"{ROOT_URL}/mbt2018-mean-ms-ssim-2-e2a1bf3f.pth.tar",
            3: f"{ROOT_URL}/mbt2018-mean-ms-ssim-3-640ce819.pth.tar",
            4: f"{ROOT_URL}/mbt2018-mean-ms-ssim-4-12626c13.pth.tar",
            5: f"{ROOT_URL}/mbt2018-mean-ms-ssim-5-1be7f059.pth.tar",
            6: f"{ROOT_URL}/mbt2018-mean-ms-ssim-6-b83bf379.pth.tar",
            7: f"{ROOT_URL}/mbt2018-mean-ms-ssim-7-ddf9644c.pth.tar",
            8: f"{ROOT_URL}/mbt2018-mean-ms-ssim-8-0cc7b94f.pth.tar",
        },
    },
    "JointAutoregressiveHierarchicalPriors": {
        "mse": {
            1: f"{ROOT_URL}/mbt2018-1-3f36cd77.pth.tar",
            2: f"{ROOT_URL}/mbt2018-2-43b70cdd.pth.tar",
            3: f"{ROOT_URL}/mbt2018-3-22901978.pth.tar",
            4: f"{ROOT_URL}/mbt2018-4-456e2af9.pth.tar",
            5: f"{ROOT_URL}/mbt2018-5-b4a046dd.pth.tar",
            6: f"{ROOT_URL}/mbt2018-6-7052e5ea.pth.tar",
            7: f"{ROOT_URL}/mbt2018-7-8ba2bf82.pth.tar",
            8: f"{ROOT_URL}/mbt2018-8-dd0097aa.pth.tar",
        },
        "ms-ssim": {
            1: f"{ROOT_URL}/mbt2018-ms-ssim-1-2878436b.pth.tar",
            2: f"{ROOT_URL}/mbt2018-ms-ssim-2-c41cb208.pth.tar",
            3: f"{ROOT_URL}/mbt2018-ms-ssim-3-d0dd64e8.pth.tar",
            4: f"{ROOT_URL}/mbt2018-ms-ssim-4-a120e037.pth.tar",
            5: f"{ROOT_URL}/mbt2018-ms-ssim-5-9b30e3b7.pth.tar",
            6: f"{ROOT_URL}/mbt2018-ms-ssim-6-f8b3626f.pth.tar",
            7: f"{ROOT_URL}/mbt2018-ms-ssim-7-16e6ff50.pth.tar",
            8: f"{ROOT_URL}/mbt2018-ms-ssim-8-0cb49d43.pth.tar",
        },
    },
    "Cheng2020Anchor": {
        "mse": {
            1: f"{ROOT_URL}/cheng2020-anchor-1-dad2ebff.pth.tar",
            2: f"{ROOT_URL}/cheng2020-anchor-2-a29008eb.pth.tar",
            3: f"{ROOT_URL}/cheng2020-anchor-3-e49be189.pth.tar",
            4: f"{ROOT_URL}/cheng2020-anchor-4-98b0b468.pth.tar",
            5: f"{ROOT_URL}/cheng2020-anchor-5-23852949.pth.tar",
            6: f"{ROOT_URL}/cheng2020-anchor-6-4c052b1a.pth.tar",
        },
        "ms-ssim": {
            1: f"{ROOT_URL}/cheng2020_anchor-ms-ssim-1-20f521db.pth.tar",
            2: f"{ROOT_URL}/cheng2020_anchor-ms-ssim-2-c7ff5812.pth.tar",
            3: f"{ROOT_URL}/cheng2020_anchor-ms-ssim-3-c23e22d5.pth.tar",
            4: f"{ROOT_URL}/cheng2020_anchor-ms-ssim-4-0e658304.pth.tar",
            5: f"{ROOT_URL}/cheng2020_anchor-ms-ssim-5-c0a95e77.pth.tar",
            6: f"{ROOT_URL}/cheng2020_anchor-ms-ssim-6-f2dc1913.pth.tar",
        },
    },
    "Cheng2020Attention": {
        "mse": {
            1: f"{ROOT_URL}/cheng2020_attn-mse-1-465f2b64.pth.tar",
            2: f"{ROOT_URL}/cheng2020_attn-mse-2-e0805385.pth.tar",
            3: f"{ROOT_URL}/cheng2020_attn-mse-3-2d07bbdf.pth.tar",
            4: f"{ROOT_URL}/cheng2020_attn-mse-4-f7b0ccf2.pth.tar",
            5: f"{ROOT_URL}/cheng2020_attn-mse-5-26c8920e.pth.tar",
            6: f"{ROOT_URL}/cheng2020_attn-mse-6-730501f2.pth.tar",
        },
        "ms-ssim": {
            1: f"{ROOT_URL}/cheng2020_attn-ms-ssim-1-c5381d91.pth.tar",
            2: f"{ROOT_URL}/cheng2020_attn-ms-ssim-2-5dad201d.pth.tar",
            3: f"{ROOT_URL}/cheng2020_attn-ms-ssim-3-5c9be841.pth.tar",
            4: f"{ROOT_URL}/cheng2020_attn-ms-ssim-4-8b2f647e.pth.tar",
            5: f"{ROOT_URL}/cheng2020_attn-ms-ssim-5-5ca1f34c.pth.tar",
            6: f"{ROOT_URL}/cheng2020_attn-ms-ssim-6-216423ec.pth.tar",
        },
    },
}

COMPRESSAI_MODEL_CFGS: Dict[str, Dict[int, Dict[str, int]]] = {
    "FactorizedPrior": {
        1: {"N": 128, "M": 192},
        2: {"N": 128, "M": 192},
        3: {"N": 128, "M": 192},
        4: {"N": 128, "M": 192},
        5: {"N": 128, "M": 192},
        6: {"N": 192, "M": 320},
        7: {"N": 192, "M": 320},
        8: {"N": 192, "M": 320},
    },
    "ScaleHyperprior": {
        1: {"N": 128, "M": 192},
        2: {"N": 128, "M": 192},
        3: {"N": 128, "M": 192},
        4: {"N": 128, "M": 192},
        5: {"N": 128, "M": 192},
        6: {"N": 192, "M": 320},
        7: {"N": 192, "M": 320},
        8: {"N": 192, "M": 320},
    },
    "MeanScaleHyperprior": {
        1: {"N": 128, "M": 192},
        2: {"N": 128, "M": 192},
        3: {"N": 128, "M": 192},
        4: {"N": 128, "M": 192},
        5: {"N": 192, "M": 320},
        6: {"N": 192, "M": 320},
        7: {"N": 192, "M": 320},
        8: {"N": 192, "M": 320},
    },
    "JointAutoregressiveHierarchicalPriors": {
        1: {"N": 192, "M": 192},
        2: {"N": 192, "M": 192},
        3: {"N": 192, "M": 192},
        4: {"N": 192, "M": 192},
        5: {"N": 192, "M": 320},
        6: {"N": 192, "M": 320},
        7: {"N": 192, "M": 320},
        8: {"N": 192, "M": 320},
    },
    "Cheng2020Anchor": {
        1: {"N": 128},
        2: {"N": 128},
        3: {"N": 128},
        4: {"N": 192},
        5: {"N": 192},
        6: {"N": 192},
    },
    "Cheng2020Attention": {
        1: {"N": 128},
        2: {"N": 128},
        3: {"N": 128},
        4: {"N": 192},
        5: {"N": 192},
        6: {"N": 192},
    },
}


def rename_compressai_key(key: str) -> str:
    """Remap legacy CompressAI checkpoint keys to match CompressLab modules."""
    if key.startswith("module."):
        key = key[7:]
    if ".downsample." in key:
        return key.replace("downsample", "skip")
    if key.startswith("entropy_bottleneck."):
        if key.startswith("entropy_bottleneck._biases."):
            return f"entropy_bottleneck._bias{key[-1]}"
        if key.startswith("entropy_bottleneck._matrices."):
            return f"entropy_bottleneck._matrix{key[-1]}"
        if key.startswith("entropy_bottleneck._factors."):
            return f"entropy_bottleneck._factor{key[-1]}"
    return key


def normalize_metric_name(metric: str) -> str:
    metric_norm = metric.lower().replace("_", "-")
    if metric_norm not in ("mse", "ms-ssim"):
        raise ValueError(f"Unsupported CompressAI pretrained metric '{metric}'. Expected 'mse' or 'ms-ssim'.")
    return metric_norm


def get_compressai_pretrained_params(model_key: str, quality: int) -> Dict[str, Any]:
    if model_key not in COMPRESSAI_MODEL_CFGS:
        supported = ", ".join(sorted(COMPRESSAI_MODEL_CFGS.keys()))
        raise ValueError(
            f"Official CompressAI pretrained weights are not available for '{model_key}'. "
            f"Supported models: {supported}."
        )

    arch_cfgs = COMPRESSAI_MODEL_CFGS[model_key]
    if quality not in arch_cfgs:
        raise ValueError(
            f"Invalid quality {quality} for '{model_key}'. Supported qualities: {sorted(arch_cfgs.keys())}."
        )

    return dict(arch_cfgs[quality])


def load_compressai_pretrained_state_dict(
    model_key: str,
    quality: int,
    metric: str = "mse",
    model_dir: Optional[str] = None,
    progress: bool = True,
) -> Dict[str, Tensor]:
    metric_norm = normalize_metric_name(metric)
    if model_key not in COMPRESSAI_MODEL_URLS:
        supported = ", ".join(sorted(COMPRESSAI_MODEL_URLS.keys()))
        raise ValueError(
            f"Official CompressAI pretrained weights are not available for '{model_key}'. "
            f"Supported models: {supported}."
        )
    if quality not in COMPRESSAI_MODEL_URLS[model_key][metric_norm]:
        valid = sorted(COMPRESSAI_MODEL_URLS[model_key][metric_norm].keys())
        raise ValueError(f"Invalid quality {quality} for '{model_key}' ({metric_norm}). Valid: {valid}.")

    url = COMPRESSAI_MODEL_URLS[model_key][metric_norm][quality]
    cache_dir = model_dir or os.path.join(PRETRAINED_CACHE_DIR, "compressai")
    os.makedirs(cache_dir, exist_ok=True)
    logging.info(f"Loading official CompressAI weights for {model_key} (metric={metric_norm}, quality={quality}) from {url}")

    state_dict = load_state_dict_from_url(
        url,
        model_dir=cache_dir,
        map_location="cpu",
        progress=progress,
    )
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    return {rename_compressai_key(k): v for k, v in state_dict.items()}
