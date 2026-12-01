import argparse
import os
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")

DATASET_INFO: Dict[str, Dict[str, Any]] = {
    "Vimeo90k_septuplet": {
        "url": "http://data.csail.mit.edu/tofu/dataset/vimeo_septuplet.zip",
    },
    "Vimeo90k_triplet": {
        "url": "http://data.csail.mit.edu/tofu/dataset/vimeo_triplet.zip",
    },
    "DIV2K_train": {
        "url": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    },
    "DIV2K_val": {
        "url": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
    },
    "Flickr2K": {
        "url": "http://cv.snu.ac.kr/research/EDSR/Flickr2K.tar",
        "prefix": "Flickr2K/Flickr2K_HR",
    },
    "CLIC2020_professional_train": {
        "url": "https://storage.googleapis.com/clic_datasets/clic2020_professional_train.zip",
    },
    "CLIC2020_mobile_train": {
        "url": "https://storage.googleapis.com/clic_datasets/clic2020_mobile_train.zip",
    },
    "CLIC2020_professional_val": {
        "url": "https://storage.googleapis.com/clic_datasets/clic2020_professional_valid.zip",
    },
    "CLIC2020_mobile_val": {
        "url": "https://storage.googleapis.com/clic_datasets/clic2020_mobile_valid.zip",
    },
    "CLIC2020_professional_test": {
        "url": "https://storage.googleapis.com/clic_datasets/clic2020_professional_test.zip",
    },
    "CLIC2020_mobile_test": {
        "url": "https://storage.googleapis.com/clic_datasets/clic2020_mobile_test.zip",
    },
    "CLIC2022_test": {
        "url": "https://storage.googleapis.com/clic2022_public/test_sets/image_test_30.zip",
    },
    "COCO2017_val": {
        "url": "http://images.cocodataset.org/zips/val2017.zip",
    },
    "Tecnick-100": {
        "url": "https://sourceforge.net/projects/testimages/files/OLD/OLD_SAMPLING/testimages.zip",
        "prefix": "RGB_OR_1200x1200",
    },
    "Tecnick-40": {
        "url": "https://sourceforge.net/projects/testimages/files/SAMPLING/8BIT/RGB/SAMPLING_8BIT_RGB_1200x1200.tar.bz2",
        "prefix": "C00C00",
    },
    "UVG": {
        "url": [
            "https://ultravideo.fi/video/Beauty_1920x1080_120fps_420_8bit_YUV_RAW.7z",
            "https://ultravideo.fi/video/Bosphorus_1920x1080_120fps_420_8bit_YUV_RAW.7z",
            "https://ultravideo.fi/video/HoneyBee_1920x1080_120fps_420_8bit_YUV_RAW.7z",
            "https://ultravideo.fi/video/Jockey_1920x1080_120fps_420_8bit_YUV_RAW.7z",
            "https://ultravideo.fi/video/ReadySetGo_1920x1080_120fps_420_8bit_YUV_RAW.7z",
            "https://ultravideo.fi/video/ShakeNDry_1920x1080_120fps_420_8bit_YUV_RAW.7z",
            "https://ultravideo.fi/video/YachtRide_1920x1080_120fps_420_8bit_YUV_RAW.7z",
        ],
    },
}


def _safe_join(base_dir: Path, rel_path: str) -> Path:
    """Resolve ``base_dir / rel_path`` and guard against path traversal (Zip Slip)."""
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel_path).resolve()
    if not str(target).startswith(str(base_resolved) + os.sep) and target != base_resolved:
        raise ValueError(f"Unsafe archive member path detected: {rel_path!r}")
    return target


def download_file(
    url: str,
    dest_path: Path,
    timeout: int = 30,
    retries: int = 3,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download ``url`` to ``dest_path`` with atomic ``.part`` writing and HTTP Range resume."""
    if dest_path.exists():
        print(f"[Skip] Archive already exists: {dest_path.name}")
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        existing_size = part_path.stat().st_size if part_path.exists() else 0
        headers = {"User-Agent": "CompressLab-Downloader/1.0"}
        if existing_size > 0:
            headers["Range"] = f"bytes={existing_size}-"

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status == 206 and existing_size > 0:
                    mode = "ab"
                    content_len = resp.headers.get("Content-Length")
                    total_size = existing_size + int(content_len) if content_len else None
                    initial = existing_size
                else:
                    mode = "wb"
                    content_len = resp.headers.get("Content-Length")
                    total_size = int(content_len) if content_len else None
                    initial = 0

                pbar = (
                    tqdm(
                        total=total_size,
                        initial=initial,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=dest_path.name,
                    )
                    if tqdm is not None
                    else None
                )
                try:
                    with open(part_path, mode) as f:
                        while True:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            f.write(chunk)
                            if pbar is not None:
                                pbar.update(len(chunk))
                finally:
                    if pbar is not None:
                        pbar.close()

            os.replace(part_path, dest_path)
            print(f"[Done] Downloaded {dest_path.name}")
            return dest_path
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last_err = err
            if attempt < retries:
                wait = 2 ** attempt
                print(f"[Warn] Download failed ({err}); retrying in {wait}s ({attempt}/{retries})...")
                time.sleep(wait)

    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}") from last_err


def _compute_single_root(names: List[str]) -> Optional[str]:
    roots = set()
    for name in names:
        clean = name.strip("/")
        if not clean:
            continue
        parts = clean.split("/")
        if len(parts) > 1 and parts[0] not in (".", ".."):
            roots.add(parts[0])
        else:
            return None
    return next(iter(roots)) if len(roots) == 1 else None


def _plan_target_relpath(
    member_name: str,
    prefix: Optional[str],
    single_root: Optional[str],
) -> Optional[str]:
    parts = Path(member_name).parts
    if ".." in parts:
        raise ValueError(f"Unsafe archive member path detected: {member_name!r}")

    clean = member_name.lstrip("/")
    if not clean:
        return None

    if prefix is not None:
        if prefix in clean and clean.lower().endswith(IMAGE_EXTENSIONS):
            return os.path.basename(clean)
        return None

    if single_root is not None:
        root_prefix = single_root + "/"
        if clean.startswith(root_prefix):
            rel = clean[len(root_prefix):]
            return rel if rel else None
        return None

    return clean


def extract_archive(archive_path: Path, target_dir: Path, prefix: Optional[str] = None) -> None:
    """Safely extract ``.zip`` or ``.tar.*`` archives into ``target_dir``."""
    target_dir.mkdir(parents=True, exist_ok=True)
    name_lower = archive_path.name.lower()

    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            members = [m for m in zf.infolist() if not m.is_dir()]
            single_root = None if prefix is not None else _compute_single_root([m.filename for m in members])
            for m in members:
                rel = _plan_target_relpath(m.filename, prefix, single_root)
                if not rel:
                    continue
                out_path = _safe_join(target_dir, rel)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m, "r") as src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            single_root = None if prefix is not None else _compute_single_root([m.name for m in members])
            for m in members:
                rel = _plan_target_relpath(m.name, prefix, single_root)
                if not rel:
                    continue
                out_path = _safe_join(target_dir, rel)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src is not None:
                    with src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    print(f"[Done] Extracted {archive_path.name} -> {target_dir}")


def extract_7z_yuv(archive_path: Path, target_dir: Path) -> None:
    """Extract ``.yuv`` files from a ``.7z`` archive into ``target_dir``."""
    try:
        import py7zr
    except ImportError as exc:
        raise ImportError("`py7zr` is required to extract .7z archives. Install it with `pip install py7zr`.") from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive_path, mode="r") as zf:
        yuv_files = [name for name in zf.getnames() if name.lower().endswith(".yuv")]
        missing = [name for name in yuv_files if not (target_dir / name).exists()]
        if not missing:
            print(f"[Skip] All .yuv files from {archive_path.name} already extracted.")
            return
        zf.extract(path=str(target_dir), targets=missing)
    print(f"[Done] Extracted {len(missing)} .yuv file(s) from {archive_path.name}")


def prepare_dataset(
    dataset: str,
    output_dir: Path,
    remove_archive: bool = False,
    timeout: int = 30,
    retries: int = 3,
) -> None:
    info = DATASET_INFO[dataset]
    target_dir = output_dir / dataset
    urls = info["url"]
    prefix = info.get("prefix")

    # Multi-archive case (e.g. UVG .7z files)
    if isinstance(urls, list):
        target_dir.mkdir(parents=True, exist_ok=True)
        for url in urls:
            filename = url.rsplit("/", 1)[-1]
            expected_yuv = target_dir / filename.replace(".7z", ".yuv")
            if expected_yuv.exists():
                print(f"[Skip] Already exists: {expected_yuv.name}")
                continue
            archive_path = output_dir / filename
            download_file(url, archive_path, timeout=timeout, retries=retries)
            extract_7z_yuv(archive_path, target_dir)
            if remove_archive and archive_path.exists():
                archive_path.unlink()
                print(f"[Done] Removed {archive_path.name}")
        return

    # Single-archive case
    if target_dir.is_dir() and any(target_dir.iterdir()):
        print(f"[Skip] Directory {target_dir} is not empty.")
        return

    filename = urls.rsplit("/", 1)[-1]
    archive_path = output_dir / filename
    download_file(urls, archive_path, timeout=timeout, retries=retries)
    extract_archive(archive_path, target_dir, prefix=prefix)

    if remove_archive and archive_path.exists():
        archive_path.unlink()
        print(f"[Done] Removed {archive_path.name}")


def main(argv: Optional[List[str]] = None) -> int:
    default_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="Download and prepare CompressLab datasets.")
    parser.add_argument("-l", "--list", action="store_true", help="List available datasets.")
    parser.add_argument("-r", "--remove", action="store_true", help="Remove archive files after extraction.")
    parser.add_argument(
        "-d",
        "--dataset",
        type=str,
        nargs="+",
        choices=list(DATASET_INFO.keys()),
        help="Dataset(s) to download and prepare.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=default_dir,
        help=f"Root directory for downloaded datasets (default: {default_dir}).",
    )
    parser.add_argument("--timeout", type=int, default=30, help="HTTP request timeout in seconds.")
    parser.add_argument("--retries", type=int, default=3, help="Number of download retries on failure.")

    args = parser.parse_args(argv)

    if args.list:
        print("Available datasets:")
        for name, meta in DATASET_INFO.items():
            src = "multi-7z" if isinstance(meta["url"], list) else "http"
            print(f"- {name} ({src})")
        return 0

    if not args.dataset:
        parser.print_help()
        return 1

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for dataset in args.dataset:
        prepare_dataset(
            dataset=dataset,
            output_dir=output_dir,
            remove_archive=args.remove,
            timeout=args.timeout,
            retries=args.retries,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
