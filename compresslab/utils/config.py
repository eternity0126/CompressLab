from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Literal, Optional, Union

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Dataset & DataLoader
# ---------------------------------------------------------------------------

class DatasetCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(description="Registered name of the dataset.")
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Keyword arguments forwarded to the dataset constructor.",
    )


class DatasetsCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: Optional[DatasetCfg] = Field(default=None, description="Training dataset.")
    val: Optional[DatasetCfg] = Field(default=None, description="Validation dataset.")
    test: List[DatasetCfg] = Field(default_factory=list, description="Testing dataset(s).")

    @field_validator("test", mode="before")
    @classmethod
    def _normalize_test_list(cls, v: Any) -> Any:
        if v is None:
            return []
        if isinstance(v, dict):
            return [v]
        return v


class DataLoaderStageCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    batch_size: int = Field(default=1, ge=1)
    num_workers: int = Field(default=4, ge=0)
    shuffle: bool = Field(default=False)
    pin_memory: bool = Field(default=True)
    persistent_workers: bool = Field(default=False)


class DataLoaderCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: DataLoaderStageCfg = Field(
        default_factory=lambda: DataLoaderStageCfg(
            batch_size=16, num_workers=4, shuffle=True, pin_memory=True, persistent_workers=True
        )
    )
    val: DataLoaderStageCfg = Field(
        default_factory=lambda: DataLoaderStageCfg(
            batch_size=1, num_workers=4, shuffle=False, pin_memory=True, persistent_workers=False
        )
    )
    test: DataLoaderStageCfg = Field(
        default_factory=lambda: DataLoaderStageCfg(
            batch_size=1, num_workers=4, shuffle=False, pin_memory=False, persistent_workers=False
        )
    )


# ---------------------------------------------------------------------------
# Loss, Optimizer, Trainer, Checkpointing, Test / Benchmark, Pretrained
# ---------------------------------------------------------------------------

class LossBaseCfg(BaseModel):
    """Base config for any modular Loss class (allows extra fields for custom losses)."""

    model_config = ConfigDict(extra="allow")

    weight: float = Field(default=1.0, ge=0.0, description="Scalar multiplier for this loss term.")
    apply_after_step: int = Field(
        default=0,
        ge=0,
        description="Global training step after which this loss term becomes active.",
    )


class LossBppCfg(LossBaseCfg):
    model_config = ConfigDict(extra="forbid")

    weight: float = Field(default=1.0, ge=0.0)


class LossMseCfg(LossBaseCfg):
    model_config = ConfigDict(extra="forbid")

    weight: float = Field(default=0.0018, ge=0.0)
    scale_255: bool = Field(
        default=True,
        description="Multiply MSE by 255^2 to match the standard CompressAI lambda convention.",
    )


class LossMsSsimCfg(LossBaseCfg):
    model_config = ConfigDict(extra="forbid")

    weight: float = Field(default=8.73, ge=0.0)


class LossL1Cfg(LossBaseCfg):
    model_config = ConfigDict(extra="forbid")

    weight: float = Field(default=1.0, ge=0.0)


class LossLpipsCfg(LossBaseCfg):
    model_config = ConfigDict(extra="forbid")

    weight: float = Field(default=0.05, ge=0.0)
    net: Literal["alex", "vgg", "squeeze"] = Field(
        default="alex",
        description="Backbone network for LPIPS ('alex', 'vgg', or 'squeeze').",
    )


LOSS_CFG_MAP: Dict[str, type[LossBaseCfg]] = {
    "bpp": LossBppCfg,
    "mse": LossMseCfg,
    "ms_ssim": LossMsSsimCfg,
    "l1": LossL1Cfg,
    "lpips": LossLpipsCfg,
}


def default_loss_cfg() -> Dict[str, LossBaseCfg]:
    return {"bpp": LossBppCfg(), "mse": LossMseCfg()}


def validate_loss_dict(v: Any) -> Dict[str, LossBaseCfg]:
    if v is None:
        return default_loss_cfg()
    if not isinstance(v, dict):
        raise ValueError(f"`loss` must be a mapping of loss_name -> config dict, got {type(v).__name__}.")
    validated: Dict[str, LossBaseCfg] = {}
    for name, item in v.items():
        if item is None:
            continue
        cfg_cls = LOSS_CFG_MAP.get(name, LossBaseCfg)
        if isinstance(item, cfg_cls):
            validated[name] = item
        elif isinstance(item, LossBaseCfg):
            validated[name] = cfg_cls.model_validate(item.model_dump())
        elif isinstance(item, dict):
            validated[name] = cfg_cls.model_validate(item)
        else:
            raise ValueError(f"Invalid config for loss '{name}': expected dict, got {type(item).__name__}.")
    return validated


def format_loss_level(loss_cfgs: Dict[str, LossBaseCfg]) -> str:
    """Format distortion loss weights as a concise tag for CSV ``level`` and artifact paths."""
    parts = [f"{name}={cfg.weight}" for name, cfg in loss_cfgs.items() if name != "bpp" and cfg.weight > 0]
    if parts:
        return "_".join(parts)
    if loss_cfgs:
        return "_".join(f"{name}={cfg.weight}" for name, cfg in loss_cfgs.items())
    return "default"


class OptimizerCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(default="Adam", description="Optimizer class name in `torch.optim`.")
    lr: float = Field(default=1e-4, gt=0.0, description="Primary model learning rate.")
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extra keyword arguments passed to the optimizer.",
    )


class TrainerCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    devices: List[int] = Field(default_factory=lambda: [0], description="GPU device indices.")
    cpu: bool = Field(default=False, description="Force CPU during inference/testing.")
    max_epochs: Optional[int] = Field(default=None, ge=1, description="Maximum training epochs.")
    max_steps: Optional[int] = Field(default=None, ge=1, description="Maximum training steps.")
    val_check_interval: int = Field(default=1, ge=1, description="Validation interval in epochs.")
    precision: str = Field(default="32", description="Lightning training precision.")
    accumulate_grad_batches: int = Field(default=1, ge=1, description="Gradient accumulation steps.")
    gradient_clip_val: float = Field(default=1.0, ge=0.0, description="Gradient norm clipping value.")
    deterministic: Union[bool, Literal["warn"]] = Field(
        default="warn",
        description="Deterministic mode for Lightning Trainer (important for entropy decoding).",
    )
    strategy: str = Field(
        default="ddp_find_unused_parameters_true",
        description="Distributed training strategy when using multiple devices.",
    )


class CheckpointingCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    every_n_epochs: int = Field(default=1, ge=1)
    save_last: bool = Field(default=True)
    resume: Optional[str] = Field(
        default="last",
        description="Checkpoint path to resume from ('last', explicit path, or null).",
    )
    pretrained_model: Optional[str] = Field(default=None)


class BenchmarkItemCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(description="Registered benchmark item name (e.g. 'BD_RATE', 'BD_CURVE').")
    params: Dict[str, Any] = Field(default_factory=dict)


class TestCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["compress", "forward"] = Field(
        default="compress",
        description="Evaluation mode: 'compress' (real entropy coding) or 'forward' (theoretical likelihoods).",
    )
    save_recon: bool = Field(default=False, description="Save reconstructed images/videos.")
    save_bitstream: bool = Field(
        default=False,
        description="Write and read back bitstreams during testing.",
    )
    metrics: List[str] = Field(
        default_factory=lambda: ["bpp", "psnr", "ms_ssim"],
        description="Metrics to compute during evaluation.",
    )
    benchmark: List[BenchmarkItemCfg] = Field(
        default_factory=list,
        description="Post-evaluation cross-model benchmark items.",
    )


class PretrainedCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        description="Whether to load official pretrained weights instead of local checkpoints.",
    )
    source: Literal["compressai"] = Field(
        default="compressai",
        description="Pretrained weight source (currently supports official 'compressai' model zoo).",
    )
    metric: Literal["mse", "ms-ssim", "ms_ssim"] = Field(
        default="mse",
        description="Target optimization metric of the official CompressAI pretrained weights.",
    )
    quality: int = Field(
        default=1,
        ge=1,
        description="Quality level to load from the official CompressAI zoo (e.g. 1..8 or 1..6).",
    )


# ---------------------------------------------------------------------------
# Model & Root Config
# ---------------------------------------------------------------------------

class ModelCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(default=None, description="Display/output name for this model.")
    key: str = Field(description="Registered model or traditional codec key.")
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Constructor keyword arguments for a single model/codec run.",
    )
    ckpt_path: Optional[str] = Field(
        default=None,
        description="Optional explicit checkpoint path for this model run (supports `sweep`).",
    )
    sweep: Optional[Dict[str, List[Any]]] = Field(
        default=None,
        description=(
            "Optional zipped parameter sweep that expands this entry into sequential model runs. "
            "Supports dot-paths like 'params.N', 'loss.lmbda', 'pretrained.quality', or top-level 'ckpt_path' "
            "(other bare keys default to 'params.<key>'). All lists in a sweep must have equal length."
        ),
    )
    pretrained: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional official pretrained weights configuration (e.g. CompressAI zoo).",
    )
    # Optional per-model overrides (merged over root defaults via `resolve_models`)
    loss: Optional[Dict[str, Any]] = Field(default=None)
    optimizer: Optional[Dict[str, Any]] = Field(default=None)
    trainer: Optional[Dict[str, Any]] = Field(default=None)
    test: Optional[Dict[str, Any]] = Field(default=None)


class ModelRuntimeCfg(BaseModel):
    """Fully resolved configuration for a single sequential model run."""
    model_config = ConfigDict(extra="forbid")

    name: str
    run_id: str = Field(
        default="0",
        description="Identifier for this sequential run within `output_dir/exp_name/name`.",
    )
    key: str
    cache_dir: str = Field(default="cache/pretrained_models")
    ckpt_path: Optional[str] = Field(default=None)
    params: Dict[str, Any] = Field(default_factory=dict)
    pretrained: PretrainedCfg = Field(default_factory=PretrainedCfg)
    loss: Dict[str, LossBaseCfg] = Field(default_factory=default_loss_cfg)
    optimizer: OptimizerCfg = Field(default_factory=OptimizerCfg)
    trainer: TrainerCfg = Field(default_factory=TrainerCfg)
    test: TestCfg = Field(default_factory=TestCfg)

    @field_validator("loss", mode="before")
    @classmethod
    def _validate_loss(cls, v: Any) -> Dict[str, LossBaseCfg]:
        return validate_loss_dict(v)


def _deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not override:
        return deepcopy(base)
    merged = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = deepcopy(v)
    return merged


def _set_nested(target: Dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur = target
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


class RootCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["train", "test", "train_and_test"] = Field(
        default="train_and_test",
        description="Execution mode: 'train', 'test', or 'train_and_test'.",
    )
    exp_name: Optional[str] = Field(
        default=None,
        description="Experiment subdirectory name under `output_dir`.",
    )
    output_dir: str = Field(default="output", description="Root output directory.")
    cache_dir: str = Field(
        default="cache/pretrained_models",
        description="Default root directory for pretrained model checkpoints.",
    )
    seed: Optional[int] = Field(default=42, description="Global random seed.")

    dataset: DatasetsCfg = Field(default_factory=DatasetsCfg)
    data_loader: DataLoaderCfg = Field(default_factory=DataLoaderCfg)
    models: Union[Dict[str, ModelCfg], List[ModelCfg]] = Field(
        default_factory=dict,
        description="Model(s) to train/evaluate sequentially. Dict keys act as default model names.",
    )

    loss: Dict[str, LossBaseCfg] = Field(default_factory=default_loss_cfg)
    optimizer: OptimizerCfg = Field(default_factory=OptimizerCfg)
    trainer: TrainerCfg = Field(default_factory=TrainerCfg)
    checkpointing: CheckpointingCfg = Field(default_factory=CheckpointingCfg)
    test: TestCfg = Field(default_factory=TestCfg)

    @field_validator("loss", mode="before")
    @classmethod
    def _validate_loss(cls, v: Any) -> Dict[str, LossBaseCfg]:
        return validate_loss_dict(v)

    def resolve_models(self) -> List[ModelRuntimeCfg]:
        """Expand zipped `sweep` entries into sequential runs and merge global defaults."""
        raw_items: List[tuple[Optional[str], ModelCfg]] = []
        if isinstance(self.models, dict):
            for dict_key, model_cfg in self.models.items():
                raw_items.append((dict_key, model_cfg))
        else:
            for model_cfg in self.models:
                raw_items.append((None, model_cfg))

        resolved: List[ModelRuntimeCfg] = []
        base_loss = {k: v.model_dump() for k, v in self.loss.items()}
        base_opt = self.optimizer.model_dump()
        base_trainer = self.trainer.model_dump()
        base_test = self.test.model_dump()

        top_level_sweep_keys = {"ckpt_path"}

        for dict_key, model_cfg in raw_items:
            base_name = model_cfg.name or dict_key or model_cfg.key
            base_pretrained = model_cfg.pretrained or {}
            base_entry: Dict[str, Any] = {
                "ckpt_path": model_cfg.ckpt_path,
                "params": deepcopy(model_cfg.params),
                "pretrained": deepcopy(base_pretrained),
                "loss": _deep_merge(base_loss, model_cfg.loss),
                "optimizer": _deep_merge(base_opt, model_cfg.optimizer),
                "trainer": _deep_merge(base_trainer, model_cfg.trainer),
                "test": _deep_merge(base_test, model_cfg.test),
            }

            sweep = dict(model_cfg.sweep or {})
            # When official pretrained weights are enabled and `pretrained.quality` is swept,
            # ignore any training-only `params.*`/`loss.*` sweep keys inherited from base model YAML.
            if base_pretrained.get("enabled", False):
                if "pretrained.quality" in sweep:
                    sweep = {"pretrained.quality": sweep["pretrained.quality"]}
                else:
                    sweep = {}

            if sweep:
                lengths = {len(v) for v in sweep.values()}
                if len(lengths) != 1:
                    raise ValueError(
                        f"All lists in `models.{base_name}.sweep` must have the same length, "
                        f"got: { {k: len(v) for k, v in sweep.items()} }"
                    )
                num_runs = next(iter(lengths))
                if num_runs == 0:
                    raise ValueError(f"`models.{base_name}.sweep` lists cannot be empty.")

                for idx in range(num_runs):
                    entry = deepcopy(base_entry)
                    for raw_key, values in sweep.items():
                        if "." in raw_key or raw_key in top_level_sweep_keys:
                            path = raw_key
                        else:
                            path = f"params.{raw_key}"
                        _set_nested(entry, path, values[idx])

                    pretrained_cfg = PretrainedCfg(**entry["pretrained"])
                    run_id = f"q{pretrained_cfg.quality}" if pretrained_cfg.enabled else str(idx)
                    resolved.append(
                        ModelRuntimeCfg(
                            name=base_name,
                            run_id=run_id,
                            key=model_cfg.key,
                            cache_dir=self.cache_dir,
                            ckpt_path=entry["ckpt_path"],
                            params=entry["params"],
                            pretrained=pretrained_cfg,
                            loss=entry["loss"],
                            optimizer=OptimizerCfg(**entry["optimizer"]),
                            trainer=TrainerCfg(**entry["trainer"]),
                            test=TestCfg(**entry["test"]),
                        )
                    )
            else:
                pretrained_cfg = PretrainedCfg(**base_entry["pretrained"])
                run_id = f"q{pretrained_cfg.quality}" if pretrained_cfg.enabled else "0"
                resolved.append(
                    ModelRuntimeCfg(
                        name=base_name,
                        run_id=run_id,
                        key=model_cfg.key,
                        cache_dir=self.cache_dir,
                        ckpt_path=base_entry["ckpt_path"],
                        params=base_entry["params"],
                        pretrained=pretrained_cfg,
                        loss=base_entry["loss"],
                        optimizer=OptimizerCfg(**base_entry["optimizer"]),
                        trainer=TrainerCfg(**base_entry["trainer"]),
                        test=TestCfg(**base_entry["test"]),
                    )
                )

        return resolved


def load_typed_root_config(cfg: DictConfig) -> RootCfg:
    """Convert a Hydra/OmegaConf DictConfig into a validated Pydantic RootCfg."""
    raw = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected root config to be a mapping, got {type(raw).__name__}.")
    raw.pop("hydra", None)
    return RootCfg(**raw)
