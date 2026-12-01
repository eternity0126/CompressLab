import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


class SequenceRandomCrop:
    """Apply the same random spatial crop to every frame in a sequence."""

    def __init__(self, size: int = 256):
        assert isinstance(size, int) and size > 0, "`size` must be a positive integer."
        self.crop_size = (size, size)

    def __call__(self, frames: List[torch.Tensor]) -> List[torch.Tensor]:
        i, j, h, w = transforms.RandomCrop.get_params(frames[0], output_size=self.crop_size)
        return [TF.crop(frame, i, j, h, w) for frame in frames]


class Vimeo90kVideoDataset(Dataset):
    """Vimeo-90K video clip dataset for neural video compression training/validation.

    Returns ``{"frames": Tensor(T, C, H, W), "filename": str, "dataset": str}``.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        tuplet: int = 7,
        num_frames: int = 5,
        crop_size: Optional[int] = 256,
        rnd_interval: bool = False,
        rnd_flip: bool = True,
    ):
        super().__init__()
        root_path = Path(root)
        prefix = {3: "tri", 7: "sep"}[tuplet]
        suffix = {"train": "trainlist", "valid": "testlist"}[split]
        list_path = root_path / f"{prefix}_{suffix}.txt"
        seq_dir = root_path / "sequences"

        if not list_path.is_file():
            raise FileNotFoundError(f"Vimeo90k split list not found: {list_path}")
        if not seq_dir.is_dir():
            raise FileNotFoundError(f"Vimeo90k sequences directory not found: {seq_dir}")

        self.dataset_name = root_path.resolve().name
        self.num_frames = min(num_frames, tuplet)
        self.rnd_interval = rnd_interval
        self.rnd_flip = rnd_flip and (split == "train")
        self.crop = SequenceRandomCrop(crop_size) if crop_size is not None else None
        self.to_tensor = transforms.ToTensor()

        with open(list_path, "r", encoding="utf-8") as f:
            self.clip_dirs: List[Path] = [seq_dir / line.strip() for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.clip_dirs)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        clip_dir = self.clip_dirs[index]
        frame_files = sorted(p for p in clip_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

        max_interval = max(1, len(frame_files) // self.num_frames)
        interval = random.randint(1, max_interval) if self.rnd_interval else 1
        selected = frame_files[::interval][: self.num_frames]

        frames = [self.to_tensor(_load_rgb(p)) for p in selected]
        if self.crop is not None:
            frames = self.crop(frames)
        if self.rnd_flip and random.random() < 0.5:
            frames = [TF.hflip(f) for f in frames]

        clip_name = f"{clip_dir.parent.name}_{clip_dir.name}"
        return {
            "frames": torch.stack(frames, dim=0),  # (T, C, H, W)
            "filename": clip_name,
            "dataset": self.dataset_name,
        }


def _parse_yuv_meta(filename: str) -> Tuple[int, int, int, str]:
    """Parse width, height, bitdepth, fmt from standard YUV filenames like
    ``Beauty_1920x1080_120fps_420_8bit_YUV_RAW.yuv``.
    """
    m_res = re.search(r"(\d+)x(\d+)", filename)
    if not m_res:
        raise ValueError(f"Cannot infer resolution WxH from YUV filename: {filename!r}")
    width, height = int(m_res.group(1)), int(m_res.group(2))
    m_bd = re.search(r"(\d+)bit", filename, flags=re.IGNORECASE)
    bitdepth = int(m_bd.group(1)) if m_bd else 8
    fmt = "yuv444" if "444" in filename else "yuv420"
    return width, height, bitdepth, fmt


class UVGDataset(Dataset):
    """Streaming UVG test dataset supporting both raw ``.yuv`` files and PNG frame folders.

    Returns lightweight sequence metadata so ``VideoCodecTrainer.test_step`` can stream
    1080p frames one-by-one without exhausting RAM.
    """

    SEQUENCES = ("Beauty", "Bosphorus", "HoneyBee", "Jockey", "ReadySetGo", "ShakeNDry", "YachtRide")

    def __init__(
        self,
        root: str,
        num_frames: int = 96,
        sequences: Optional[List[str]] = None,
    ):
        super().__init__()
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"UVG root directory does not exist: {root_path}")

        self.dataset_name = root_path.resolve().name
        self.num_frames = num_frames
        target_seqs = sequences or list(self.SEQUENCES)
        self.items: List[Dict[str, Any]] = []

        # 1. Prefer raw .yuv files (as downloaded by `dataset/download.py -d UVG`)
        yuv_files = sorted(root_path.glob("*.yuv"))
        if yuv_files:
            for yuv in yuv_files:
                seq_name = yuv.stem.split("_")[0]
                if target_seqs and seq_name not in target_seqs:
                    continue
                width, height, bitdepth, fmt = _parse_yuv_meta(yuv.name)
                self.items.append({
                    "yuv_path": str(yuv),
                    "width": width,
                    "height": height,
                    "bitdepth": bitdepth,
                    "fmt": fmt,
                    "num_frames": num_frames,
                    "filename": seq_name,
                    "dataset": self.dataset_name,
                })
        else:
            # 2. Fallback to extracted PNG subfolders: root/<SeqName>/*.png
            for seq_name in target_seqs:
                seq_dir = root_path / seq_name
                if not seq_dir.is_dir():
                    continue
                frames = sorted(
                    str(p) for p in seq_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
                if num_frames > 0:
                    frames = frames[:num_frames]
                if frames:
                    self.items.append({
                        "frame_paths": frames,
                        "filename": seq_name,
                        "dataset": self.dataset_name,
                    })

        if not self.items:
            raise ValueError(f"No UVG .yuv files or PNG frame folders found under: {root_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.items[index]


class VideoFolderDataset(Dataset):
    """Generic streaming video test dataset (subfolders of PNG/JPG frames or raw ``.yuv`` files)."""

    def __init__(self, root: str, num_frames: int = 96):
        super().__init__()
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"Video dataset root does not exist: {root_path}")

        self.dataset_name = root_path.resolve().name
        self.items: List[Dict[str, Any]] = []

        for yuv in sorted(root_path.rglob("*.yuv")):
            width, height, bitdepth, fmt = _parse_yuv_meta(yuv.name)
            self.items.append({
                "yuv_path": str(yuv),
                "width": width,
                "height": height,
                "bitdepth": bitdepth,
                "fmt": fmt,
                "num_frames": num_frames,
                "filename": yuv.stem,
                "dataset": self.dataset_name,
            })

        if not self.items:
            for sub in sorted(p for p in root_path.iterdir() if p.is_dir()):
                frames = sorted(
                    str(p) for p in sub.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
                if num_frames > 0:
                    frames = frames[:num_frames]
                if frames:
                    self.items.append({
                        "frame_paths": frames,
                        "filename": sub.name,
                        "dataset": self.dataset_name,
                    })

        if not self.items:
            raise ValueError(f"No video sequences (.yuv or frame folders) found under: {root_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.items[index]
