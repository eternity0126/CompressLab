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

    _HAS_TORCH = True
    _HAS_PYDANTIC_V2 = int(pydantic.__version__.split(".")[0]) >= 2
except Exception:
    _HAS_TORCH = False
    _HAS_PYDANTIC_V2 = False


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


def _ensure_optional_ext_stubs():
    """Fallback stubs when optional SciPy or unbuilt C++ rANS extensions are unavailable."""
    try:
        import scipy.stats  # noqa: F401
    except Exception:
        scipy_mod = types.ModuleType("scipy")
        stats_mod = types.ModuleType("scipy.stats")

        class _Norm:
            @staticmethod
            def ppf(q):
                return 0.0

        stats_mod.norm = _Norm()
        scipy_mod.stats = stats_mod
        sys.modules["scipy"] = scipy_mod
        sys.modules["scipy.stats"] = stats_mod

    if "compresslab._CXX" not in sys.modules:
        try:
            import compresslab._CXX  # noqa: F401
        except ImportError:
            cxx_mod = types.ModuleType("compresslab._CXX")
            cxx_mod.pmf_to_quantized_cdf = lambda pmf, precision: [0, 1 << precision]
            sys.modules["compresslab._CXX"] = cxx_mod

    if "compresslab.ans" not in sys.modules:
        try:
            import compresslab.ans  # noqa: F401
        except ImportError:
            ans_mod = types.ModuleType("compresslab.ans")

            class _StubAns:
                pass

            ans_mod.BufferedRansEncoder = _StubAns
            ans_mod.RansDecoder = _StubAns
            ans_mod.RansEncoder = _StubAns
            sys.modules["compresslab.ans"] = ans_mod


@unittest.skipUnless(_HAS_TORCH, "Requires PyTorch")
class TestNewLossyCodecs(unittest.TestCase):
    def test_dcae_forward_and_backward(self):
        _ensure_optional_ext_stubs()
        from compresslab.codec.lossy_image_compression.dcae import DCAE

        # Lightweight dimensions for fast CPU unit test
        model = DCAE(
            N=32,
            M=40,
            num_slices=5,
            max_support_slices=5,
            feature_dim=(16, 24, 32),
            block_num=(1, 1, 1),
            dict_num=16,
            dict_head_num=2,
            head_dim=(8, 8, 8, 8, 8, 8),
        )
        x = torch.rand(1, 3, 128, 128)
        out = model(x)

        self.assertEqual(out["x_hat"].shape, x.shape)
        self.assertIn("y", out["likelihoods"])
        self.assertIn("z", out["likelihoods"])

        if _HAS_PYDANTIC_V2:
            _ensure_omegaconf_stub()
            from compresslab.loss import get_losses
            from compresslab.utils.config import validate_loss_dict

            losses = get_losses(validate_loss_dict({"bpp": {"weight": 1.0}, "mse": {"weight": 0.01}}))
            total = sum(lf(out, x) for lf in losses)
            total.backward()
            self.assertIsNotNone(model.dt.grad)
            self.assertGreater(model.dt.grad.abs().sum().item(), 0.0)

    def test_qarv_forward_and_backward(self):
        _ensure_optional_ext_stubs()
        from compresslab.codec.lossy_image_compression.qarv import QARV

        # Lightweight dimensions for fast CPU unit test (preserves official qarv_base module structure)
        model = QARV(
            lmb=256.0,
            enc_dims=(16, 24, 32, 32, 32),
            dec_dims=(32, 32, 24, 16, 16),
            z_dims=(4, 4, 8, 4),
            enc_depths=(1, 1, 1, 1, 1),
            latent_depths=(1, 1, 1, 1),
            dec_tail_depth=1,
            lmb_embed_dim=(32, 32),
        )
        x = torch.rand(1, 3, 64, 64)
        out = model(x)

        self.assertEqual(out["x_hat"].shape, x.shape)
        self.assertEqual(set(out["likelihoods"].keys()), {"z0", "z1", "z2", "z3"})

        if _HAS_PYDANTIC_V2:
            _ensure_omegaconf_stub()
            from compresslab.loss import get_losses
            from compresslab.utils.config import validate_loss_dict

            losses = get_losses(validate_loss_dict({"bpp": {"weight": 1.0}, "mse": {"weight": 0.01}}))
            total = sum(lf(out, x) for lf in losses)
            total.backward()
            self.assertIsNotNone(model.bias.grad)
            self.assertGreater(model.bias.grad.abs().sum().item(), 0.0)

    def test_hpcm_forward_and_backward(self):
        _ensure_optional_ext_stubs()
        from compresslab.codec.lossy_image_compression.hpcm import HPCM

        # Lightweight dimensions for fast CPU unit test (preserves official HPCM_Base structure)
        model = HPCM(M=16, N=16, c1=16, c2=16, c3=32, num_heads=4)
        x = torch.rand(1, 3, 128, 128)
        out = model(x)

        self.assertEqual(out["x_hat"].shape, x.shape)
        self.assertEqual(set(out["likelihoods"].keys()), {"y", "z"})

        if _HAS_PYDANTIC_V2:
            _ensure_omegaconf_stub()
            from compresslab.loss import get_losses
            from compresslab.utils.config import validate_loss_dict

            losses = get_losses(validate_loss_dict({"bpp": {"weight": 1.0}, "mse": {"weight": 0.01}}))
            total = sum(lf(out, x) for lf in losses)
            total.backward()
            self.assertIsNotNone(model.means_hyper.grad)
            self.assertGreater(model.adaptive_params_list[0].grad.abs().sum().item(), 0.0)

    def test_aeic_pixel_codec_me_and_se(self):
        import importlib.util

        _ensure_optional_ext_stubs()
        spec = importlib.util.spec_from_file_location(
            "_test_aeic_layers",
            PROJECT_ROOT / "compresslab/codec/generative_image_compression/aeic/layers.py",
        )
        aeic_layers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(aeic_layers)
        PixelCodec = aeic_layers.PixelCodec

        x = torch.randn(1, 3, 64, 64)
        for codec_type in ("AEIC-ME", "AEIC-SE"):
            codec = PixelCodec(codec_type=codec_type).eval()
            with torch.no_grad():
                l_T, residual, likelihoods = codec.inference(x)
            self.assertEqual(l_T.shape, (1, 320, 8, 8))
            self.assertEqual(residual.shape, (1, 256, 8, 8))
            self.assertEqual(set(likelihoods.keys()), {"y", "z"})

    def test_ditic_latent_codec_and_prompter(self):
        import importlib.util

        _ensure_optional_ext_stubs()
        spec = importlib.util.spec_from_file_location(
            "_test_ditic_layers",
            PROJECT_ROOT / "compresslab/codec/generative_image_compression/ditic/layers.py",
        )
        ditic_layers = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ditic_layers)
        LatentCodec = ditic_layers.LatentCodec
        LatentConditionAlignment = ditic_layers.LatentConditionAlignment

        codec = LatentCodec(ch_emd=32, channel=32, channel_out=32).eval()
        prompter = LatentConditionAlignment(in_channels=320, embed_dim=64, num_tokens=77).eval()

        lq_latent = torch.randn(1, 32, 8, 8)
        latent2 = torch.randn(1, 320, 16, 16)
        with torch.no_grad():
            out = codec(lq_latent, latent2)
            cond = prompter(out["prompt"])

        self.assertEqual(out["mean"].shape, (1, 32, 8, 8))
        self.assertEqual(out["scale"].shape, (1, 32, 8, 8))
        self.assertEqual(out["res"].shape, (1, 32, 8, 8))
        self.assertEqual(out["prompt"].shape, (1, 320, 8, 8))
        self.assertEqual(set(out["likelihoods"].keys()), {"y", "z"})
        self.assertEqual(cond.shape, (1, 77, 64))


if __name__ == "__main__":
    unittest.main()
