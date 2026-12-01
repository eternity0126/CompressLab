import logging
import os
import subprocess
import sys

from PIL import Image

from compresslab.core.transforms.functional import rgb2ycbcr, ycbcr2rgb  # noqa: F401

BPG_BUILD_DIR = "third_party/BPG"
HM_BUILD_DIR = "third_party/HM/bin"
VTM_BUILD_DIR = "third_party/VTM/bin"

IMG_EXTENSIONS = {".jpg", ".png"}


def get_filesize(filepath: str) -> int:
    """Return file size in bytes of `filepath`."""
    if not os.path.isfile(filepath):
        raise ValueError(f'Invalid file "{filepath}".')
    return os.stat(filepath).st_size


def read_image(filepath: str, mode: str = "RGB") -> Image.Image:
    """Return PIL image in the specified `mode` format."""
    if not os.path.isfile(filepath):
        raise ValueError(f'Invalid file "{filepath}".')
    with Image.open(filepath) as img:
        return img.convert(mode)


def run_command(cmd, ignore_returncodes=None):
    cmd = [str(c) for c in cmd]
    try:
        rv = subprocess.check_output(cmd)
        return rv.decode("ascii")
    except subprocess.CalledProcessError as err:
        if ignore_returncodes is not None and err.returncode in ignore_returncodes:
            return err.output
        logging.error(err.output.decode("utf-8"))
        sys.exit(1)


def get_ffmpeg_version():
    rv = run_command(["ffmpeg", "-version"])
    return rv.split()[2]


def get_bpg_version(encoder_path):
    rv = run_command([encoder_path, "-h"], ignore_returncodes=[1])
    return rv.split()[4]
