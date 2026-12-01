import importlib.util
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def _load_submodule(name: str, rel_path: str):
    """Load a submodule directly so tests do not require optional `lightning` via `base/__init__.py`."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
class TestMetricsAndPadding(unittest.TestCase):
    def test_metrics_result_dict_and_attr_access(self):
        metrics_mod = _load_submodule("_test_cl_metrics", "compresslab/codec/base/metrics.py")
        MetricsResult = metrics_mod.MetricsResult

        res = MetricsResult(psnr=torch.tensor(32.5), mse=torch.tensor(0.001))
        self.assertAlmostEqual(res.psnr.item(), 32.5, places=4)
        self.assertAlmostEqual(res["psnr"].item(), 32.5, places=4)
        self.assertIsNone(res.nonexistent_metric)

        res.custom_score = 0.95
        self.assertEqual(res["custom_score"], 0.95)

        log_dict = res.to_log_dict()
        self.assertIn("psnr", log_dict)
        self.assertIn("mse", log_dict)
        self.assertIn("custom_score", log_dict)

        filtered = res.to_log_dict(include=["psnr"])
        self.assertEqual(set(filtered.keys()), {"psnr"})

    def test_count_bits_in_strings(self):
        metrics_mod = _load_submodule("_test_cl_metrics", "compresslab/codec/base/metrics.py")
        _count_bits_in_strings = metrics_mod._count_bits_in_strings

        self.assertEqual(_count_bits_in_strings(b"abcd"), 32)
        self.assertEqual(_count_bits_in_strings([[b"ab"], [b"cdef"]]), 48)
        with self.assertRaises(TypeError):
            _count_bits_in_strings([123])

    def test_evaluator_lazy_init_and_pixel_metrics(self):
        metrics_mod = _load_submodule("_test_cl_metrics", "compresslab/codec/base/metrics.py")
        MetricsEvaluator = metrics_mod.MetricsEvaluator

        evaluator = MetricsEvaluator()
        # No heavy backbones loaded at init
        self.assertEqual(evaluator._metric_cache, {})

        x = torch.rand(1, 3, 64, 64)
        x_hat = (x + 0.02 * torch.randn_like(x)).clamp(0.0, 1.0)
        res = evaluator(
            x,
            x_hat,
            strings=[[b"\x00" * 512]],
            metrics=["bpp", "psnr", "psnr_y", "psnr_yuv", "mae"],
        )

        # 512 bytes * 8 bits / (64 * 64 pixels) = 1.0 bpp
        self.assertAlmostEqual(res.bpp, 1.0, places=5)
        self.assertGreater(res.psnr.item(), 20.0)
        self.assertGreater(res.psnr_y.item(), 20.0)
        self.assertGreater(res.psnr_yuv.item(), 20.0)
        self.assertGreater(res.mae.item(), 0.0)
        # Still zero external backbones loaded for pixel-only metrics
        self.assertEqual(evaluator._metric_cache, {})

    def test_evaluator_runs_under_no_grad(self):
        metrics_mod = _load_submodule("_test_cl_metrics", "compresslab/codec/base/metrics.py")
        MetricsEvaluator = metrics_mod.MetricsEvaluator

        evaluator = MetricsEvaluator()
        x = torch.full((1, 3, 16, 16), 0.5)
        x_hat = torch.full((1, 3, 16, 16), 0.7, requires_grad=True)
        res = evaluator(x, x_hat, metrics=["mse", "psnr"])
        self.assertFalse(res.mse.requires_grad)
        self.assertFalse(res.psnr.requires_grad)

    def test_pad_to_multiple_and_unpad(self):
        utils_mod = _load_submodule("_test_cl_utils", "compresslab/codec/base/utils.py")
        pad_to_multiple = utils_mod.pad_to_multiple
        unpad = utils_mod.unpad

        # Already divisible -> zero copy
        x_div = torch.randn(1, 3, 64, 128)
        padded_div, padding_div = pad_to_multiple(x_div, multiple=64)
        self.assertIs(padded_div, x_div)
        self.assertEqual(padding_div, (0, 0, 0, 0))
        self.assertIs(unpad(padded_div, padding_div), x_div)

        # Non-divisible -> padded to multiple of 64 and exact roundtrip
        x_odd = torch.randn(2, 3, 50, 77)
        padded, padding = pad_to_multiple(x_odd, multiple=64)
        self.assertEqual(padded.shape[-2], 64)
        self.assertEqual(padded.shape[-1], 128)
        recovered = unpad(padded, padding)
        self.assertEqual(recovered.shape, x_odd.shape)
        self.assertTrue(torch.equal(recovered, x_odd))


if __name__ == "__main__":
    unittest.main()
