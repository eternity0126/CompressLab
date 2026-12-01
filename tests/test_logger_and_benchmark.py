import csv
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import matplotlib  # noqa: F401
    import numpy as np  # noqa: F401

    _HAS_MATPLOTLIB = True
except Exception:
    _HAS_MATPLOTLIB = False


def _ensure_lightweight_stubs():
    """Stub torch / omegaconf / pydantic BenchmarkItemCfg if absent in a lightweight env."""
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            torch_mod = types.ModuleType("torch")

            class _FakeTensor:
                pass

            torch_mod.Tensor = _FakeTensor
            sys.modules["torch"] = torch_mod

    if "compresslab.utils.config" not in sys.modules:
        try:
            import compresslab.utils.config  # noqa: F401
        except Exception:
            cfg_mod = types.ModuleType("compresslab.utils.config")

            class BenchmarkItemCfg:
                def __init__(self, key: str, params=None):
                    self.key = key
                    self.params = params or {}

            cfg_mod.BenchmarkItemCfg = BenchmarkItemCfg
            sys.modules["compresslab.utils.config"] = cfg_mod


@unittest.skipUnless(_HAS_MATPLOTLIB, "Requires working numpy + matplotlib")
class TestLoggerAndBenchmark(unittest.TestCase):
    def test_metrics_logger_csv_merge_and_iqr_filter(self):
        _ensure_lightweight_stubs()
        from compresslab.utils.logger import MetricsLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            logger = MetricsLogger(save_dir=tmpdir)
            # Dataset path should normalize to basename "kodak"
            for t in (10.0, 10.2, 10.1, 9.9, 500.0):  # 500.0 is an outlier
                logger.log(
                    "/data/datasets/kodak/",
                    "TestCodec",
                    "q1",
                    {"bpp": 0.25, "psnr": 31.0, "enc_time(ms)": t},
                )
            logger.save()

            csv_path = os.path.join(tmpdir, "metrics.csv")
            self.assertTrue(os.path.isfile(csv_path))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "metrics.pkl")))

            # Second logger instance merges another level cleanly
            logger2 = MetricsLogger(save_dir=tmpdir)
            logger2.log("kodak", "TestCodec", "q2", {"bpp": 0.50, "psnr": 34.0, "enc_time(ms)": 12.0})
            logger2.save()

            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["dataset"], "kodak")
            self.assertEqual(rows[0]["name"], "TestCodec")
            self.assertEqual(rows[0]["level"], "q1")
            # IQR outlier 500.0 filtered out -> mean around 10.05
            self.assertLess(float(rows[0]["enc_time(ms)"]), 15.0)
            self.assertEqual(rows[1]["level"], "q2")

    def test_benchmark_summary_bd_curve_and_bd_rate(self):
        _ensure_lightweight_stubs()
        from compresslab.utils.benchmark import Benchmark
        from compresslab.utils.config import BenchmarkItemCfg
        from compresslab.utils.logger import MetricsLogger

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create two models with 4 RD points each (minimum for cubic spline BD-Rate)
            for model_name, psnr_offset in (("AnchorCodec", 0.0), ("ProposedCodec", 1.2)):
                ml = MetricsLogger(save_dir=os.path.join(tmpdir, model_name))
                for i, (bpp, psnr) in enumerate(
                    [(0.15, 29.0), (0.30, 31.5), (0.60, 34.2), (1.00, 36.8)], start=1
                ):
                    ml.log("kodak", model_name, f"q{i}", {"bpp": bpp, "psnr": psnr + psnr_offset})
                ml.save()

            Benchmark(
                exp_dir=tmpdir,
                eval_items=[
                    BenchmarkItemCfg(key="BD_CURVE", params={"metrics": ["psnr"]}),
                    BenchmarkItemCfg(key="BD_RATE", params={"baseline": "AnchorCodec", "metric": "psnr"}),
                ],
            )

            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "summary_metrics.csv")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "rd_curve_kodak_psnr.png")))
            self.assertTrue(os.path.isfile(os.path.join(tmpdir, "rd_curve_kodak_psnr.pdf")))

            bd_rate_csv = os.path.join(tmpdir, "bd_rate_kodak_psnr.csv")
            self.assertTrue(os.path.isfile(bd_rate_csv))
            with open(bd_rate_csv, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            proposed_rows = [r for r in rows if r["name"] == "ProposedCodec"]
            self.assertEqual(len(proposed_rows), 1)
            # Higher PSNR at same bpp => negative BD-Rate (bitrate savings)
            self.assertLess(float(proposed_rows[0]["bd_rate(%)"]), 0.0)


if __name__ == "__main__":
    unittest.main()
