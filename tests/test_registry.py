import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from compresslab.utils.registry import DataRegistry, ModelRegistry, discover_classes_ast  # noqa: E402
import compresslab.codec  # noqa: F401, E402
import compresslab.data  # noqa: F401, E402


class TestRegistry(unittest.TestCase):
    def test_model_registry_discovers_expected_codecs(self):
        expected = {
            "FactorizedPrior",
            "ScaleHyperprior",
            "MeanScaleHyperprior",
            "Cheng2020Anchor",
            "TCM",
            "DCAE",
            "QARV",
            "HPCM",
            "AEIC",
            "AEIC_ME",
            "AEIC_SE",
            "DiTIC",
            "JPEG",
            "BPG",
            "HM",
            "VTM",
            "DCVCRT",
            "DCVCUF",
        }
        registered = set(ModelRegistry._map.keys())
        self.assertTrue(expected.issubset(registered), f"Missing codecs: {expected - registered}")
        self.assertEqual(len(registered), 32)

    def test_model_registry_excludes_private_and_base_classes(self):
        for excluded in (
            "_YUVReferenceCodec",
            "TraditionalCodec",
            "PillowCodec",
            "BinaryCodec",
            "BasicTrainer",
            "ImageCodecTrainer",
        ):
            self.assertFalse(ModelRegistry.contains(excluded), f"{excluded} should not be registered")

    def test_data_registry_discovers_expected_datasets(self):
        expected = {
            "ImageFolderDataset",
            "CIFAR10Dataset",
            "Vimeo90kDataset",
            "Vimeo90kVideoDataset",
            "VideoFolderDataset",
            "UVGDataset",
        }
        registered = set(DataRegistry._map.keys())
        self.assertEqual(registered, expected)
        self.assertFalse(DataRegistry.contains("PreprocessOutput"))

    def test_registry_get_missing_and_get_path(self):
        self.assertIsNone(ModelRegistry.get("NonExistentCodec"))
        self.assertEqual(ModelRegistry.get("NonExistentCodec", default="fallback"), "fallback")

        vtm_path = ModelRegistry.get_path("VTM")
        self.assertIsNotNone(vtm_path)
        self.assertTrue(os.path.isfile(vtm_path))
        self.assertTrue(vtm_path.endswith("models.py"))

    def test_discover_classes_ast_transitive_and_private(self):
        code = (
            "class Base: pass\n"
            "class _Helper(Base): pass\n"
            "class PublicChild(_Helper): pass\n"
            "class Unrelated: pass\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = os.path.join(tmpdir, "sample.py")
            with open(p, "w", encoding="utf-8") as f:
                f.write(code)
            found = discover_classes_ast(p, {"Base"})
        self.assertEqual(found, ["PublicChild"])


if __name__ == "__main__":
    unittest.main()
