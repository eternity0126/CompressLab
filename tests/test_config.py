import os
import sys
import types
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import pydantic

    _HAS_PYDANTIC_V2 = int(pydantic.__version__.split(".")[0]) >= 2
except Exception:
    _HAS_PYDANTIC_V2 = False


def _ensure_omegaconf_stub():
    """Install a minimal omegaconf stub if omegaconf is not installed in the test env."""
    if "omegaconf" in sys.modules:
        return
    try:
        import omegaconf  # noqa: F401
        return
    except ImportError:
        pass

    mod = types.ModuleType("omegaconf")

    class DictConfig(dict):
        pass

    class OmegaConf:
        @staticmethod
        def to_container(cfg, resolve=True):
            return dict(cfg) if isinstance(cfg, dict) else cfg

    mod.DictConfig = DictConfig
    mod.OmegaConf = OmegaConf
    sys.modules["omegaconf"] = mod


def _load_config_module():
    _ensure_omegaconf_stub()
    from compresslab.utils import config as cfg_mod

    return cfg_mod


@unittest.skipUnless(_HAS_PYDANTIC_V2, "Requires pydantic v2")
class TestConfig(unittest.TestCase):
    def test_resolve_models_zipped_sweep_and_ckpt_path(self):
        cfg_mod = _load_config_module()
        root = cfg_mod.RootCfg.model_validate(
            {
                "mode": "test",
                "output_dir": "/tmp/exp",
                "cache_dir": "/tmp/cache",
                "dataset": {"test": [{"key": "ImageFolderDataset", "params": {"root": "/data/kodak"}}]},
                "models": {
                    "fp": {
                        "key": "FactorizedPrior",
                        "params": {"N": 128, "M": 192},
                        "loss": {"bpp": {"weight": 1.0}, "mse": {"weight": 0.0018}},
                        "sweep": {
                            "params.N": [128, 192],
                            "params.M": [192, 320],
                            "loss.mse.weight": [0.0018, 0.0483],
                            "ckpt_path": ["/tmp/cache/q1.pth", "/tmp/cache/q6.pth"],
                        },
                    }
                },
            }
        )
        resolved = root.resolve_models()
        self.assertEqual(len(resolved), 2)
        self.assertEqual(resolved[0].params, {"N": 128, "M": 192})
        self.assertEqual(resolved[0].ckpt_path, "/tmp/cache/q1.pth")
        self.assertAlmostEqual(resolved[0].loss["mse"].weight, 0.0018)
        self.assertEqual(resolved[1].params, {"N": 192, "M": 320})
        self.assertEqual(resolved[1].ckpt_path, "/tmp/cache/q6.pth")
        self.assertAlmostEqual(resolved[1].loss["mse"].weight, 0.0483)
        self.assertAlmostEqual(resolved[1].loss["bpp"].weight, 1.0)

    def test_loss_cfg_validation(self):
        cfg_mod = _load_config_module()
        parsed = cfg_mod.validate_loss_dict(
            {
                "bpp": {"weight": 1.0},
                "mse": {"weight": 0.0035, "scale_255": True},
                "lpips": {"weight": 0.05, "net": "vgg", "apply_after_step": 1000},
            }
        )
        self.assertIsInstance(parsed["bpp"], cfg_mod.LossBppCfg)
        self.assertIsInstance(parsed["mse"], cfg_mod.LossMseCfg)
        self.assertIsInstance(parsed["lpips"], cfg_mod.LossLpipsCfg)
        self.assertEqual(parsed["lpips"].apply_after_step, 1000)
        self.assertEqual(cfg_mod.format_loss_level(parsed), "mse=0.0035_lpips=0.05")

        # Unknown field on built-in strict config should fail
        with self.assertRaises(ValueError):
            cfg_mod.validate_loss_dict({"mse": {"weight": 0.01, "unknown_flag": True}})

        # Negative weight should fail
        with self.assertRaises(ValueError):
            cfg_mod.validate_loss_dict({"mse": {"weight": -1.0}})

    def test_test_cfg_metrics_override(self):
        cfg_mod = _load_config_module()
        t_default = cfg_mod.TestCfg()
        self.assertEqual(t_default.mode, "compress")

        t = cfg_mod.TestCfg(mode="forward", metrics=["psnr", "psnr_y", "ms_ssim", "fid"])
        self.assertEqual(t.mode, "forward")
        self.assertEqual(t.metrics, ["psnr", "psnr_y", "ms_ssim", "fid"])

        with self.assertRaises(ValueError):
            cfg_mod.TestCfg(mode="invalid_mode")

    def test_all_experiment_yamls_valid_syntax(self):
        exp_dir = PROJECT_ROOT / "config" / "experiment"
        yaml_files = sorted(exp_dir.rglob("*.yaml"))
        self.assertGreaterEqual(len(yaml_files), 20)
        for path in yaml_files:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            self.assertIsInstance(data, dict, f"{path} did not parse to a dict")


if __name__ == "__main__":
    unittest.main()
