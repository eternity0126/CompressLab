import os
import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from torchvision.datasets.utils import check_integrity

from .base import BaseDataset

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def _load_rgb_image(path: str) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


class ImageFolderDataset(BaseDataset):
    """Generic image dataset that recursively loads images from one or more directories.

    Always returns a dict: ``{"image": Tensor, "filename": str, "dataset": str}``.
    """

    def __init__(
        self,
        max_size: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        assert isinstance(self.root, (str, list)), "The `root` should be a string or a list of strings."
        roots = [self.root] if isinstance(self.root, str) else list(self.root)

        self.samples: List[Tuple[str, str]] = []
        for r in roots:
            root_path = Path(r)
            if not root_path.exists():
                raise FileNotFoundError(f"Dataset root directory does not exist: {root_path}")
            dataset_name = root_path.resolve().name
            for dirpath, _, files in os.walk(root_path):
                for file in sorted(files):
                    if file.lower().endswith(IMAGE_EXTENSIONS):
                        self.samples.append((os.path.join(dirpath, file), dataset_name))
                        if max_size is not None and len(self.samples) >= max_size:
                            break
                if max_size is not None and len(self.samples) >= max_size:
                    break

        if not self.samples:
            raise ValueError(f"No image files ({IMAGE_EXTENSIONS}) found under: {roots}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, dataset_name = self.samples[index]
        image = self.transform(_load_rgb_image(img_path))
        filename = os.path.splitext(os.path.basename(img_path))[0]
        return {
            "image": image,
            "filename": filename,
            "dataset": dataset_name,
        }


# https://github.com/InterDigitalInc/CompressAI/blob/master/compressai/datasets/vimeo90k.py
class Vimeo90kDataset(BaseDataset):
    """Load a Vimeo-90K structured dataset.

    Always returns a dict: ``{"image": Tensor, "filename": str, "dataset": str}``.
    """

    def __init__(
        self,
        split: str = "train",
        tuplet: int = 3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert isinstance(self.root, str), "The `root` should be a string."
        root_path = Path(self.root)
        list_path = root_path / self._list_filename(split, tuplet)
        if not list_path.exists():
            raise FileNotFoundError(f"Vimeo90k split list not found: {list_path}")

        self.dataset_name = root_path.resolve().name
        with open(list_path, "r", encoding="utf-8") as f:
            self.samples: List[Tuple[str, str]] = [
                (
                    str(root_path / "sequences" / line.strip() / f"im{idx}.png"),
                    f"{line.strip().replace('/', '_')}_im{idx}",
                )
                for line in f
                if line.strip() != ""
                for idx in range(1, tuplet + 1)
            ]

    def __getitem__(self, index: int):
        img_path, filename = self.samples[index]
        image = _load_rgb_image(img_path)
        if self.transform is not None:
            image = self.transform(image)
        return {
            "image": image,
            "filename": filename,
            "dataset": self.dataset_name,
        }

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _list_filename(split: str, tuplet: int) -> str:
        tuplet_prefix = {3: "tri", 7: "sep"}[tuplet]
        list_suffix = {"train": "trainlist", "valid": "testlist"}[split]
        return f"{tuplet_prefix}_{list_suffix}.txt"


class CIFAR10Dataset(BaseDataset):
    """`CIFAR10 <https://www.cs.toronto.edu/~kriz/cifar.html>`_ Dataset.

    Always returns a dict: ``{"image": Tensor, "filename": str, "dataset": str}``.
    """

    train_list = [
        ["data_batch_1", "c99cafc152244af753f735de768cd75f"],
        ["data_batch_2", "d4bba439e000b95fd0a9bffe97cbabec"],
        ["data_batch_3", "54ebc095f3ab1f0389bbae665268c751"],
        ["data_batch_4", "634d18415352ddfa80567beed471001a"],
        ["data_batch_5", "482c414d41f54cd18b22e5b47cb7c3cb"],
    ]

    test_list = [
        ["test_batch", "40351d587109b95175f43aff81a1287e"],
    ]
    meta = {
        "filename": "batches.meta",
        "key": "label_names",
        "md5": "5ff9c542aee3614f3951f8cda6e48888",
    }

    def __init__(
        self,
        train: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        assert isinstance(self.root, str), "The `root` should be a string."
        self.train = train
        self.dataset_name = Path(self.root).resolve().name

        if not self._check_integrity():
            raise RuntimeError("Dataset not found or corrupted. Run `dataset/download.py -d CIFAR10` first.")

        downloaded_list = self.train_list if self.train else self.test_list

        self.data = []
        for file_name, _ in downloaded_list:
            file_path = os.path.join(self.root, file_name)
            with open(file_path, "rb") as f:
                entry = pickle.load(f, encoding="latin1")
                self.data.append(entry["data"])

        self.data = np.vstack(self.data).reshape(-1, 3, 32, 32)
        self.data = self.data.transpose((0, 2, 3, 1))  # convert to HWC

        self._load_meta()

    def _load_meta(self) -> None:
        path = os.path.join(self.root, self.meta["filename"])
        if not check_integrity(path, self.meta["md5"]):
            raise RuntimeError("Dataset metadata file not found or corrupted.")

    def __getitem__(self, index: int):
        img = Image.fromarray(self.data[index])
        if self.transform is not None:
            img = self.transform(img)
        split_tag = "train" if self.train else "test"
        return {
            "image": img,
            "filename": f"cifar10_{split_tag}_{index:05d}",
            "dataset": self.dataset_name,
        }

    def __len__(self) -> int:
        return len(self.data)

    def _check_integrity(self) -> bool:
        for filename, md5 in self.train_list + self.test_list:
            fpath = os.path.join(self.root, filename)
            if not check_integrity(fpath, md5):
                return False
        return True
