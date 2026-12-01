import importlib
import inspect
import logging
import math
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torchmetrics")
warnings.filterwarnings("ignore", module="torch.autograd.graph")


def list_registries():
    """Fast path for `--list`: uses AST lazy discovery without importing heavy ML libraries."""
    import compresslab.data  # noqa: F401 - lazy-registers datasets
    import compresslab.codec  # noqa: F401 - lazy-registers models
    import compresslab.utils.registry
    from compresslab.utils.registry import Registry

    registry_names = [
        clsname
        for clsname, _ in inspect.getmembers(compresslab.utils.registry, inspect.isclass)
        if issubclass(getattr(compresslab.utils.registry, clsname), Registry) and clsname != "Registry"
    ]
    for registry in registry_names:
        getattr(compresslab.utils.registry, registry).summary()


def _build_model_module(model):
    from compresslab.codec.base import BasicTrainer
    from compresslab.utils.constant import TRAINER_DEFAULT_FILENAME
    from compresslab.utils.registry import ModelRegistry

    raw_path = ModelRegistry.get_path(model.key)
    if raw_path is None:
        raise KeyError(f"{model.key} isn't registered.")

    model_path = Path(raw_path)
    model_class = ModelRegistry.get(model.key)
    logging.info(
        f"Using model: {model_class.__name__}, params: {model.params}, "
        f"loss: {model.loss}, optimizer: {model.optimizer}, test: {model.test}"
    )

    if issubclass(model_class, BasicTrainer):
        return model_class(**model.params, cfg=model)

    if (model_path.parent / TRAINER_DEFAULT_FILENAME).exists():
        module_file = model_path.parent / TRAINER_DEFAULT_FILENAME
    elif (model_path.parent.parent / TRAINER_DEFAULT_FILENAME).exists():
        module_file = model_path.parent.parent / TRAINER_DEFAULT_FILENAME
    else:
        raise FileNotFoundError(
            f"{TRAINER_DEFAULT_FILENAME} not found in {model_path.parent} or {model_path.parent.parent}"
        )

    module_path_str = str(module_file).replace(os.sep, ".").removesuffix(".py")
    idx = module_path_str.rfind("compresslab")
    if idx != -1:
        module_path_str = module_path_str[idx:]
    module = importlib.import_module(module_path_str)

    lightning_classes = [
        cls
        for _, cls in inspect.getmembers(module, inspect.isclass)
        if issubclass(cls, BasicTrainer) and cls.__module__ == module.__name__
    ]
    if not lightning_classes:
        raise ValueError(f"No class inheriting from `BasicTrainer` found in {module_file}")
    assert len(lightning_classes) == 1, (
        f"Found multiple Trainers in {module_file}. Please ensure only one class inherits from `BasicTrainer`."
    )

    lightning_cls = lightning_classes[0]
    return lightning_cls(model_class=model_class, params=model.params, cfg=model)


def _run_hydra():
    import hydra
    import torch
    from lightning import Trainer, seed_everything
    from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary, RichProgressBar
    from lightning.pytorch.loggers import TensorBoardLogger
    from omegaconf import DictConfig, OmegaConf

    import compresslab.data  # noqa: F401 - lazy-registers datasets
    import compresslab.codec  # noqa: F401 - lazy-registers codecs
    from compresslab.codec.lossy_image_compression.traditional.models import TraditionalCodec
    from compresslab.data import DataModule
    from compresslab.utils.benchmark import Benchmark
    from compresslab.utils.config import load_typed_root_config
    from compresslab.utils.constant import LOGGING_EVERY_N_STEP
    from compresslab.utils.logging import logging as _custom_logging  # noqa: F401
    from compresslab.utils.registry import ModelRegistry

    @hydra.main(version_base=None, config_path="config", config_name="main")
    def main(raw_cfg: DictConfig):
        cfg = load_typed_root_config(raw_cfg)

        if cfg.seed is not None:
            seed_everything(cfg.seed, workers=True)

        exp_dir = os.path.join(cfg.output_dir, cfg.exp_name or "default")
        os.makedirs(exp_dir, exist_ok=True)
        OmegaConf.save(raw_cfg, os.path.join(exp_dir, "config.yaml"), resolve=True)

        resolved_models = cfg.resolve_models()
        if not resolved_models:
            logging.warning("No models configured. Nothing to run.")
            return

        run_train = cfg.mode in ("train", "train_and_test")
        run_test = cfg.mode in ("test", "train_and_test")
        datamodule = None

        for model in resolved_models:
            out_dir = os.path.join(exp_dir, model.name)
            model_class = ModelRegistry.get(model.key)
            if model_class is None:
                logging.error(f"{model.key} isn't registered. Skipping...")
                continue

            # Traditional codec
            if issubclass(model_class, TraditionalCodec):
                if run_test:
                    if not cfg.dataset.test:
                        raise ValueError("Traditional codecs require at least one `dataset.test` entry.")
                    for test_ds in cfg.dataset.test:
                        test_data_dir = test_ds.params["root"]
                        codec = model_class(
                            save_dir=out_dir,
                            test_data_dir=test_data_dir,
                            save_recon_imgs=model.test.save_recon,
                            metrics=model.test.metrics,
                            **model.params,
                        )
                        codec.run()
                continue

            # Lazily initialize DataModule once for learning-based codecs
            if datamodule is None:
                datamodule = DataModule(
                    datasets=cfg.dataset,
                    data_loader=cfg.data_loader,
                    num_devices=len(cfg.trainer.devices),
                    test_only=not run_train,
                )
                if datamodule.test_only:
                    run_train = False

            # Learning-based codec
            modelmodule = _build_model_module(model)

            ckpt_dir = os.path.join(out_dir, "checkpoints", model.run_id)
            hparams_yaml_path = os.path.join(out_dir, f"hparams_{model.run_id}.yaml")
            if not os.path.exists(hparams_yaml_path):
                os.makedirs(out_dir, exist_ok=True)
                OmegaConf.save(OmegaConf.create(model.model_dump()), hparams_yaml_path)
            else:
                saved = OmegaConf.to_container(OmegaConf.load(hparams_yaml_path), resolve=True)
                if isinstance(saved, dict) and (saved.get("key") != model.key or saved.get("params") != model.params):
                    logging.warning(f"Model hyperparams mismatch: {saved} vs {model.model_dump()}")

            t_cfg = model.trainer
            if run_train:
                if t_cfg.max_steps is None and t_cfg.max_epochs is None:
                    raise ValueError("Please specify either `trainer.max_steps` or `trainer.max_epochs`.")

                train_len = len(datamodule.train_dataloader())
                num_devices = max(1, len(t_cfg.devices))
                num_epoch = (
                    t_cfg.max_epochs
                    if t_cfg.max_epochs is not None
                    else math.ceil(t_cfg.max_steps / train_len * num_devices)
                )
                num_steps = num_epoch * train_len // num_devices

                trainer = Trainer(
                    accelerator="gpu" if torch.cuda.is_available() and not t_cfg.cpu else "cpu",
                    devices=1 if t_cfg.cpu or not torch.cuda.is_available() else t_cfg.devices,
                    strategy=t_cfg.strategy if len(t_cfg.devices) > 1 and not t_cfg.cpu else "auto",
                    max_steps=num_steps,
                    max_epochs=num_epoch,
                    check_val_every_n_epoch=t_cfg.val_check_interval,
                    default_root_dir=out_dir,
                    log_every_n_steps=LOGGING_EVERY_N_STEP,
                    precision=t_cfg.precision,
                    accumulate_grad_batches=t_cfg.accumulate_grad_batches,
                    gradient_clip_val=t_cfg.gradient_clip_val if t_cfg.gradient_clip_val > 0 else None,
                    callbacks=[
                        RichProgressBar(),
                        ModelCheckpoint(
                            dirpath=ckpt_dir,
                            every_n_epochs=cfg.checkpointing.every_n_epochs,
                            save_last=cfg.checkpointing.save_last,
                        ),
                        RichModelSummary(max_depth=3),
                    ],
                    logger=TensorBoardLogger(save_dir=out_dir, name="lightning_logs", version=model.run_id),
                    deterministic=t_cfg.deterministic,
                )
                trainer.fit(modelmodule, datamodule, ckpt_path=cfg.checkpointing.resume)

            if run_test:
                use_cpu = t_cfg.cpu or not torch.cuda.is_available()
                trainer = Trainer(
                    accelerator="cpu" if use_cpu else "gpu",
                    devices=1 if use_cpu else [t_cfg.devices[0]],
                    default_root_dir=out_dir,
                    callbacks=[RichProgressBar()],
                    logger=False,
                    deterministic=t_cfg.deterministic,
                )

                if model.pretrained.enabled or model.ckpt_path is not None or getattr(modelmodule, "_weights_loaded", False):
                    trainer.test(modelmodule, datamodule, ckpt_path=None)
                else:
                    mse_ckpt = os.path.join(ckpt_dir, "mse.ckpt")
                    ms_ssim_ckpt = os.path.join(ckpt_dir, "ms_ssim.ckpt")
                    if os.path.exists(mse_ckpt):
                        trainer.test(modelmodule, datamodule, ckpt_path=mse_ckpt)
                    if os.path.exists(ms_ssim_ckpt):
                        trainer.test(modelmodule, datamodule, ckpt_path=ms_ssim_ckpt)
                    if not os.path.exists(mse_ckpt) and not os.path.exists(ms_ssim_ckpt):
                        ckpt_path = cfg.checkpointing.pretrained_model or cfg.checkpointing.resume
                        if ckpt_path == "last":
                            last_ckpt = os.path.join(ckpt_dir, "last.ckpt")
                            ckpt_path = last_ckpt if os.path.exists(last_ckpt) else None
                        trainer.test(modelmodule, datamodule, ckpt_path=ckpt_path)

        if run_test and cfg.test.benchmark:
            Benchmark(Path(exp_dir), cfg.test.benchmark)

        logging.info("Finish.")

    main()


if __name__ == "__main__":
    if "--list" in sys.argv or "-l" in sys.argv:
        list_registries()
        sys.exit(0)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    _run_hydra()
