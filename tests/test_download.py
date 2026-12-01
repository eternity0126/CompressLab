import io
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import download as dl  # noqa: E402


class TestDatasetDownload(unittest.TestCase):
    def test_cli_list_and_empty_args(self):
        script = str(PROJECT_ROOT / "dataset" / "download.py")

        res_list = subprocess.run(
            [sys.executable, script, "--list"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_list.returncode, 0)
        self.assertIn("DIV2K_val", res_list.stdout)

        res_empty = subprocess.run(
            [sys.executable, script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_empty.returncode, 1)

    def test_extract_zip_strips_single_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "sample.zip"
            out_dir = Path(tmpdir) / "out"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("wrapper_dir/img1.png", b"PNG1")
                zf.writestr("wrapper_dir/img2.png", b"PNG2")

            dl.extract_archive(zip_path, out_dir)
            self.assertTrue((out_dir / "img1.png").is_file())
            self.assertTrue((out_dir / "img2.png").is_file())
            self.assertFalse((out_dir / "wrapper_dir").exists())

    def test_extract_zip_blocks_zip_slip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = Path(tmpdir) / "evil.zip"
            out_dir = Path(tmpdir) / "out"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("../escaped.txt", b"evil")

            with self.assertRaises(ValueError):
                dl.extract_archive(zip_path, out_dir)
            self.assertFalse((Path(tmpdir) / "escaped.txt").exists())

    def test_extract_tar_gz_prefix_filter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tar_path = Path(tmpdir) / "sample.tar.gz"
            out_dir = Path(tmpdir) / "out"
            with tarfile.open(tar_path, "w:gz") as tf:
                for name, data in (
                    ("valid/a.png", b"AAA"),
                    ("other/b.png", b"BBB"),
                ):
                    info = tarfile.TarInfo(name=name)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))

            dl.extract_archive(tar_path, out_dir, prefix="valid/")
            self.assertTrue((out_dir / "a.png").is_file())
            self.assertFalse((out_dir / "b.png").exists())


if __name__ == "__main__":
    unittest.main()
