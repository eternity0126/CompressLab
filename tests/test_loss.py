import sys
import types
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import pydantic
    import torch

    _HAS_DEPS = int(pydantic.__version__.split(".")[0]) >= 2
except Exception:
    _HAS_DEPS = False


def _ensure_omegaconf_stub():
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


@unittest.skipUnless(_HAS_DEPS, "Requires PyTorch + pydantic v2")
class TestModularLoss(unittest.TestCase):
    def test_get_losses_bpp_mse_l1_and_gradient(self):
        _ensure_omegaconf_stub()
        from compresslab.loss import get_losses
        from compresslab.utils.config import validate_loss_dict

        loss_cfgs = validate_loss_dict(
            {
                "bpp": {"weight": 1.0},
                "mse": {"weight": 0.01, "scale_255": True},
                "l1": {"weight": 0.5, "apply_after_step": 10},
            }
        )
        losses = get_losses(loss_cfgs)
        self.assertEqual(len(losses), 3)

        target = torch.full((1, 3, 16, 16), 0.5)
        x_hat = torch.full((1, 3, 16, 16), 0.6, requires_grad=True)
        # Likelihood = 0.5 per symbol for (1, 1, 16, 16) -> 1 bit per pixel
        lik = torch.full((1, 1, 16, 16), 0.5)
        pred = {"x_hat": x_hat, "likelihoods": {"y": lik}}

        # At step 0, l1 (apply_after_step=10) should be inactive (0.0)
        vals_step0 = {lf.name: lf(pred, target, global_step=0) for lf in losses}
        self.assertAlmostEqual(vals_step0["bpp"].item(), 1.0, places=5)
        expected_mse = 0.01 * (0.1 ** 2) * (255.0 ** 2)
        self.assertAlmostEqual(vals_step0["mse"].item(), expected_mse, places=4)
        self.assertAlmostEqual(vals_step0["l1"].item(), 0.0, places=6)

        # At step 10, l1 becomes active
        vals_step10 = {lf.name: lf(pred, target, global_step=10) for lf in losses}
        self.assertAlmostEqual(vals_step10["l1"].item(), 0.5 * 0.1, places=5)

        total = sum(vals_step10.values())
        total.backward()
        self.assertIsNotNone(x_hat.grad)
        self.assertGreater(x_hat.grad.abs().sum().item(), 0.0)

    def test_lpips_loss_is_lazy_and_stateless_in_state_dict(self):
        _ensure_omegaconf_stub()
        from compresslab.loss import get_losses
        from compresslab.utils.config import validate_loss_dict

        loss_cfgs = validate_loss_dict({"lpips": {"weight": 0.05, "net": "alex"}})
        losses = get_losses(loss_cfgs)
        self.assertEqual(losses[0]._backbone_cache, {})
        self.assertEqual(len(losses.state_dict()), 0)

    def test_register_custom_loss_and_unknown_error(self):
        _ensure_omegaconf_stub()
        from compresslab.loss import LOSSES, Loss, get_losses, register_loss
        from compresslab.utils.config import LossBaseCfg, validate_loss_dict

        class DummyCustomLoss(Loss[LossBaseCfg]):
            name = "dummy_custom"

            def compute_loss(self, prediction, target):
                return (prediction["x_hat"] - target).abs().max()

        register_loss("dummy_custom", DummyCustomLoss)
        try:
            cfgs = validate_loss_dict({"dummy_custom": {"weight": 2.0}})
            losses = get_losses(cfgs)
            t = torch.zeros(1, 3, 8, 8)
            p = {"x_hat": torch.full((1, 3, 8, 8), 0.25)}
            self.assertAlmostEqual(losses[0](p, t).item(), 0.5, places=5)
        finally:
            LOSSES.pop("dummy_custom", None)

        with self.assertRaises(ValueError):
            get_losses(validate_loss_dict({"nonexistent_loss": {"weight": 1.0}}))


if __name__ == "__main__":
    unittest.main()
