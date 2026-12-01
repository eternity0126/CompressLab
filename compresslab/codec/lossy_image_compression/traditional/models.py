"""
Modify from `compressai/utils/bench/codec.py`
"""

from abc import ABC, abstractmethod
import io
import logging
import os
import platform
import sys
import time
from tempfile import mkstemp
from typing import Any, Dict, List, Sequence, Union

import numpy as np
import torch
from PIL import Image
from rich.progress import BarColumn, Progress, TimeElapsedColumn, TimeRemainingColumn
from torchvision.transforms import functional as TF

from compresslab.codec.base.metrics import MetricsEvaluator
from compresslab.utils.logger import MetricsLogger
from .utils import *


class TraditionalCodec(ABC):
    def __init__(
        self,
        test_data_dir: str,
        quality: Union[int, List[int]],
        save_dir: str,
        save_recon_imgs: bool = False,
        metrics: Sequence[str] = ("bpp", "psnr", "ms_ssim"),
    ):
        """
        Args:
            test_data_dir (str): Directory containing the images to be processed.
            quality (Union[int, List[int]]): Quality level(s) for the codec.
            save_dir (str): Directory where the metrics will be saved.
            save_recon_imgs (bool): Whether to save reconstructed images.
            metrics (Sequence[str]): Evaluation metrics to compute via ``MetricsEvaluator``.
        """
        self.data_dir = test_data_dir
        self.quality = quality if isinstance(quality, list) else [quality]
        self.save_dir = save_dir
        self.save_recon_imgs = save_recon_imgs
        self.metrics = list(metrics)
        self.metrics_evaluator = MetricsEvaluator()
        os.makedirs(self.save_dir, exist_ok=True)
        self.temp_dir = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), self.save_dir)

    def _load_img(self, img_path: str) -> Image.Image:
        return read_image(os.path.abspath(img_path))

    def _evaluate_pair(
        self,
        img: Image.Image,
        rec: Image.Image,
        bits: float,
        quality: int,
        enc_time: float,
        dec_time: float,
    ) -> Dict[str, Any]:
        x = TF.to_tensor(img.convert("RGB")).unsqueeze(0)
        x_hat = TF.to_tensor(rec.convert("RGB")).unsqueeze(0)
        bpp = float(bits) / (img.size[0] * img.size[1])

        res = self.metrics_evaluator.evaluate(x, x_hat, metrics=self.metrics)
        res.bpp = bpp
        self.metrics_evaluator.update_distribution(
            x,
            x_hat,
            dataset=self.data_dir,
            name=self.name,
            level=f"q{quality}",
            metrics=self.metrics,
        )
        out = res.to_log_dict(include=self.metrics)
        out["bpp"] = bpp
        out["encoding_time(s)"] = enc_time
        out["decoding_time(s)"] = dec_time
        return out

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError()

    @abstractmethod
    def _run_impl(self, img_path, quality, *args, **kwargs) -> Dict[str, Any]:
        raise NotImplementedError("Subclasses should implement this method.")

    def run(self):
        self.logger = MetricsLogger(self.save_dir)
        image_files = [
            f for f in sorted(os.listdir(self.data_dir))
            if f.lower().endswith(tuple(IMG_EXTENSIONS))
        ]

        with Progress(
            "[progress.description]{task.description}",
            BarColumn(),
            "{task.completed}/{task.total}",
            TimeElapsedColumn(),
            "•",
            TimeRemainingColumn(),
        ) as progress:
            task1 = progress.add_task(f"[white]Codec: {self.name}", total=len(self.quality))
            task2 = progress.add_task("[white]Level: ...", total=len(image_files))
            for quality in self.quality:
                progress.update(task1, description=f"[white]Codec: {self.name}")
                progress.update(task2, completed=0, description=f"[white]Level: {quality}")
                for filename in image_files:
                    img_path = os.path.join(self.data_dir, filename)
                    metrics = self._run_impl(img_path, quality)
                    if metrics:
                        self.logger.log(
                            dataset=self.data_dir,
                            name=self.name,
                            level=f"q{quality}",
                            log_dict=metrics,
                        )
                    progress.advance(task2, advance=1)
                progress.advance(task1, advance=1)

        dist_results = self.metrics_evaluator.compute_distribution(reset=True)
        for (dataset, name, level), scores in dist_results.items():
            self.logger.log_without_avg(dataset, name, level, scores)

        self.logger.save()


class PillowCodec(TraditionalCodec):

    fmt = None

    def _run_impl(self, img_path: str, quality: int) -> Dict[str, Any]:
        img = self._load_img(img_path)
        start = time.time()
        tmp = io.BytesIO()
        img.save(tmp, format=self.fmt, quality=quality)
        enc_time = time.time() - start
        tmp.seek(0)
        bits = tmp.getbuffer().nbytes * 8

        start = time.time()
        rec = Image.open(tmp)
        rec.load()
        dec_time = time.time() - start

        metrics = self._evaluate_pair(img, rec, bits, quality, enc_time, dec_time)

        if self.save_recon_imgs:
            filename = os.path.splitext(os.path.basename(img_path))[0]
            psnr = metrics.get("psnr", 0.0)
            psnr_val = psnr.item() if isinstance(psnr, torch.Tensor) else psnr
            rec_path = os.path.join(self.save_dir, f"q{quality}", f"{filename}_{metrics['bpp']:.4f}_{psnr_val:.2f}.png")
            os.makedirs(os.path.dirname(rec_path), exist_ok=True)
            rec.save(rec_path)

        return metrics



class JPEG(PillowCodec):

    fmt = "jpeg"
    
    @property
    def name(self) -> str:
        return "JPEG"

class WebP(PillowCodec):
    
    fmt = "webp"

    @property
    def name(self) -> str:
        return "WebP"

class BinaryCodec(TraditionalCodec):

    fmt = None

    def _run_impl(self, img_path: str, quality: int) -> Dict[str, Any]:
        fd0, png_filepath = mkstemp(suffix=".png", dir=self.temp_dir)
        fd1, out_filepath = mkstemp(suffix=self.fmt, dir=self.temp_dir)
        try:
            # Encode
            start = time.time()
            run_command(self._get_encode_cmd(img_path, quality, out_filepath))
            enc_time = time.time() - start
            size = get_filesize(out_filepath)

            # Decode
            start = time.time()
            run_command(self._get_decode_cmd(out_filepath, png_filepath))
            dec_time = time.time() - start

            rec = read_image(png_filepath)
        finally:
            os.close(fd0)
            if os.path.exists(png_filepath):
                os.remove(png_filepath)
            os.close(fd1)
            if os.path.exists(out_filepath):
                os.remove(out_filepath)

        img = self._load_img(img_path)
        metrics = self._evaluate_pair(img, rec, float(size) * 8, quality, enc_time, dec_time)

        if self.save_recon_imgs:
            filename = os.path.splitext(os.path.basename(img_path))[0]
            psnr = metrics.get("psnr", 0.0)
            psnr_val = psnr.item() if isinstance(psnr, torch.Tensor) else psnr
            rec_path = os.path.join(self.save_dir, f"q{quality}", f"{filename}_{metrics['bpp']:.4f}_{psnr_val:.2f}.png")
            os.makedirs(os.path.dirname(rec_path), exist_ok=True)
            rec.save(rec_path)

        return metrics


    def _get_encode_cmd(self, in_filepath, quality, out_filepath):
        raise NotImplementedError()

    def _get_decode_cmd(self, out_filepath, rec_filepath):
        raise NotImplementedError()

class JPEG2000(BinaryCodec):
    
    fmt = ".jp2"

    @property
    def name(self) -> str:
        return "JPEG2000"
    
    @property
    def description(self) -> str:
        return f"JPEG 2000. ffmpeg version {get_ffmpeg_version()}"
    

    def _get_encode_cmd(self, in_filepath, quality, out_filepath):
        cmd = [
            "ffmpeg",
            "-loglevel",
            "panic",
            "-y",
            "-i",
            in_filepath,
            "-vcodec",
            "jpeg2000",
            "-pix_fmt",
            "yuv444p",
            "-c:v",
            "libopenjpeg",
            "-compression_level",
            quality,
            out_filepath,
        ]
        return cmd

    def _get_decode_cmd(self, out_filepath, rec_filepath):
        cmd = ["ffmpeg", "-loglevel", "panic", "-y", "-i", out_filepath, rec_filepath]
        return cmd
    

class BPG(BinaryCodec):
    "BPG from Fabrice Bellard"

    fmt = ".bpg"

    @property
    def name(self) -> str:
        return (
            f"BPG {self.bitdepth}b {self.subsampling_mode} {self.encoder} "
            f"{self.color_mode}"
        )
    
    @property
    def description(self) -> str:
        return f"BPG. Version {get_bpg_version(self.encoder_path)}"

    def __init__(
            self, 
            build_dir: str = BPG_BUILD_DIR,
            encoder_path: str = "bpgenc",
            decoder_path: str = "bpgdec",
            subsampling_mode: str = "444", 
            bitdepth: int = 8,
            color_mode: str = "ycbcr",
            encoder: str = "x265",
            **kwargs
        ):
        """
        Args:
            encoder_path (str): Path to the BPG encoder executable.
            decoder_path (str): Path to the BPG decoder executable.
            subsampling_mode (str): Chroma subsampling mode, either "444" or "420".
            bitdepth (int): Bit depth of the image, either 8 or 10.
            color_mode (str): Color mode, either "ycbcr" or "rgb".
            encoder (str): Encoder to use, either "x265" or "jctvc
        """
        super().__init__(**kwargs)

        assert subsampling_mode in ["444", "420"]
        assert bitdepth in [8, 10]
        assert color_mode in ["ycbcr", "rgb"]
        assert encoder in ["x265", "jctvc"]

        self.subsampling_mode = subsampling_mode
        self.bitdepth = bitdepth
        self.color_mode = color_mode
        self.encoder_path = os.path.join(build_dir, encoder_path)
        self.decoder_path = os.path.join(build_dir, decoder_path)
        self.encoder = encoder

    def _get_encode_cmd(self, img_path: str, quality: int, out_filepath):
        if not 0 <= int(quality) <= 51:
            raise ValueError(f"Quality {quality} is out of range [0, 51].")
        
        cmd = [
            self.encoder_path,
            "-o",
            out_filepath,
            "-q",
            str(quality),
            "-f",
            self.subsampling_mode,
            "-e",
            self.encoder,
            "-c",
            self.color_mode,
            "-b",
            self.bitdepth,
            img_path
        ]
        return cmd
    
    def _get_decode_cmd(self, out_filepath: str, rec_filepath: str):
        cmd = [self.decoder_path, "-o", rec_filepath, out_filepath]
        return cmd
        

class _YUVReferenceCodec(TraditionalCodec):
    """Shared base for YUV-444 reference codecs (HM / VTM)."""

    fmt = ".bin"
    min_quality: int = 0
    max_quality: int = 51

    def __init__(
        self,
        config: str,
        build_dir: str,
        rgb: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.encoder_path = self.get_encoder_path(build_dir)
        self.decoder_path = self.get_decoder_path(build_dir)
        self.config_path = os.path.join(build_dir, "../cfg", config)
        self.rgb = rgb

    def get_encoder_path(self, build_dir: str) -> str:
        raise NotImplementedError

    def get_decoder_path(self, build_dir: str) -> str:
        raise NotImplementedError

    def _extra_encode_args(self) -> List[str]:
        return []

    def _build_encode_cmd(
        self,
        yuv_path: str,
        out_filepath: str,
        width: int,
        height: int,
        quality: int,
    ) -> List[Any]:
        cmd: List[Any] = [
            self.encoder_path,
            "-i",
            yuv_path,
            "-c",
            self.config_path,
            "-q",
            quality,
            "-o",
            os.devnull,
            "-b",
            out_filepath,
            "-wdt",
            width,
            "-hgt",
            height,
            "-fr",
            "1",
            "-f",
            "1",
            "--InputChromaFormat=444",
            "--InputBitDepth=8",
            *self._extra_encode_args(),
            "--ConformanceWindowMode=1",
        ]
        if self.rgb:
            cmd += [
                "--InputColourSpaceConvert=RGBtoGBR",
                "--SNRInternalColourSpace=1",
                "--OutputInternalColourSpace=0",
            ]
        return cmd

    def _build_decode_cmd(self, out_filepath: str, yuv_path: str) -> List[Any]:
        cmd: List[Any] = [self.decoder_path, "-b", out_filepath, "-o", yuv_path, "-d", "8"]
        if self.rgb:
            cmd += ["--OutputColourSpaceConvert=GBRtoRGB"]
        return cmd

    def _run_impl(self, img_path: str, quality: int) -> Dict[str, Any]:
        if not self.min_quality <= quality <= self.max_quality:
            logging.warning(
                f"Quality {quality} is out of range [{self.min_quality}, {self.max_quality}]. Skipping."
            )
            return {}

        bitdepth = 8
        max_val = 2 ** bitdepth - 1

        img = self._load_img(img_path)
        arr = np.asarray(img, dtype=np.uint8).transpose((2, 0, 1))  # (C, H, W)
        height, width = arr.shape[1:]

        if not self.rgb:
            rgb = torch.from_numpy(arr.copy()).float() / max_val
            arr = np.clip(rgb2ycbcr(rgb).numpy(), 0, 1)
            arr = (arr * max_val).astype(np.uint8)

        fd, yuv_path = mkstemp(suffix=".yuv", dir=self.temp_dir)
        os.close(fd)
        out_filepath = os.path.splitext(yuv_path)[0] + self.fmt

        try:
            with open(yuv_path, "wb") as f:
                f.write(arr.tobytes())

            # Encode
            encode_cmd = self._build_encode_cmd(yuv_path, out_filepath, width, height, quality)
            start = time.time()
            run_command(encode_cmd)
            enc_time = time.time() - start

            # Remove encoder input before decoding into the same path
            if os.path.exists(yuv_path):
                os.unlink(yuv_path)

            # Decode
            decode_cmd = self._build_decode_cmd(out_filepath, yuv_path)
            start = time.time()
            run_command(decode_cmd)
            dec_time = time.time() - start

            # Reconstruct image and measure bitstream size
            rec_arr = np.fromfile(yuv_path, dtype=np.uint8).reshape(arr.shape)
            rec_arr = rec_arr.astype(np.float32) / max_val
            if not self.rgb:
                rec_arr = ycbcr2rgb(torch.from_numpy(rec_arr.copy())).numpy()

            total_bits = float(get_filesize(out_filepath) * 8)
        finally:
            for tmp_path in (yuv_path, out_filepath):
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        rec = Image.fromarray(
            (rec_arr.clip(0, 1).transpose(1, 2, 0) * max_val).astype(np.uint8)
        )

        metrics = self._evaluate_pair(img, rec, total_bits, quality, enc_time, dec_time)

        if self.save_recon_imgs:
            filename = os.path.splitext(os.path.basename(img_path))[0]
            psnr = metrics.get("psnr", 0.0)
            psnr_val = psnr.item() if isinstance(psnr, torch.Tensor) else psnr
            rec_path = os.path.join(
                self.save_dir, f"q{quality}", f"{filename}_{metrics['bpp']:.4f}_{psnr_val:.2f}.png"
            )
            os.makedirs(os.path.dirname(rec_path), exist_ok=True)
            rec.save(rec_path)

        return metrics


class HM(_YUVReferenceCodec):
    """HM: HEVC reference software"""

    min_quality = 0
    max_quality = 51

    @property
    def name(self) -> str:
        return "HM"

    def __init__(self, config: str, build_dir: str = HM_BUILD_DIR, rgb: bool = False, **kwargs):
        super().__init__(config=config, build_dir=build_dir, rgb=rgb, **kwargs)

    def get_encoder_path(self, build_dir: str) -> str:
        return os.path.join(build_dir, "TAppEncoderStatic")

    def get_decoder_path(self, build_dir: str) -> str:
        return os.path.join(build_dir, "TAppDecoderStatic")

    def _extra_encode_args(self) -> List[str]:
        return ["--SEIDecodedPictureHash", "--Level=5.1"]


class VTM(_YUVReferenceCodec):
    """VTM: VVC reference software"""

    min_quality = 0
    max_quality = 63

    @property
    def name(self) -> str:
        return "VTM"

    def __init__(self, config: str, build_dir: str = VTM_BUILD_DIR, rgb: bool = False, **kwargs):
        super().__init__(config=config, build_dir=build_dir, rgb=rgb, **kwargs)

    def get_encoder_path(self, build_dir: str) -> str:
        elfnames = {
            "Linux": "EncoderAppStatic",
            "Darwin": "EncoderApp",
        }
        if platform.system() not in elfnames:
            raise NotImplementedError(f"Unsupported platform: {platform.system()}")
        return os.path.join(build_dir, elfnames[platform.system()])

    def get_decoder_path(self, build_dir: str) -> str:
        elfnames = {
            "Linux": "DecoderAppStatic",
            "Darwin": "DecoderApp",
        }
        if platform.system() not in elfnames:
            raise NotImplementedError(f"Unsupported platform: {platform.system()}")
        return os.path.join(build_dir, elfnames[platform.system()])
