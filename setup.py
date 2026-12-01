import os
import shutil
import sys
from glob import glob
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import find_packages, setup

cwd = Path(__file__).resolve().parent

package_name = "compresslab"
version = "0.1.0"


def get_extensions():
    is_msvc = sys.platform == "win32"
    debug = bool(os.getenv("DEBUG_BUILD"))

    if is_msvc:
        extra_compile_args = ["/std:c++17", "/Od" if debug else "/O2"]
    else:
        extra_compile_args = ["-std=c++17"]
        extra_compile_args += ["-O0", "-g", "-UNDEBUG"] if debug else ["-O3"]

    return [
        Pybind11Extension(
            name=f"{package_name}.ans",
            sources=glob("compresslab/core/cpp_exts/rans/*.cpp"),
            language="c++",
            include_dirs=["compresslab/core/cpp_exts/rans"],
            extra_compile_args=extra_compile_args,
        ),
        Pybind11Extension(
            name=f"{package_name}._CXX",
            sources=glob("compresslab/core/cpp_exts/ops/*.cpp"),
            language="c++",
            extra_compile_args=extra_compile_args,
        ),
        Pybind11Extension(
            name=f"{package_name}._dcvc_uf_rans",
            sources=glob("compresslab/core/cpp_exts/dcvc_uf_rans/*.cpp"),
            language="c++",
            include_dirs=["compresslab/core/cpp_exts/dcvc_uf_rans"],
            extra_compile_args=extra_compile_args,
        ),
        Pybind11Extension(
            name=f"{package_name}._dcvc_rt_rans",
            sources=glob("compresslab/core/cpp_exts/dcvc_rt_rans/*.cpp"),
            language="c++",
            include_dirs=["compresslab/core/cpp_exts/dcvc_rt_rans"],
            extra_compile_args=extra_compile_args,
        ),
    ]


def get_rust_extensions():
    """Optionally build the Rust `zipf_encoding` extension (required only by DiffC)."""
    if os.getenv("COMPRESSLAB_BUILD_RUST", "").lower() in ("0", "false", "no"):
        return []

    cargo_toml = cwd / "compresslab/codec/generative_image_compression/diffc/rcc/arithmetic-coding/python-bindings/Cargo.toml"
    if not cargo_toml.exists():
        return []

    if shutil.which("cargo") is None:
        print(
            "[compresslab] Rust `cargo` not found on PATH; skipping optional `compresslab.zipf_encoding` "
            "(only needed for DiffC).",
            file=sys.stderr,
        )
        return []

    try:
        from setuptools_rust import Binding, RustExtension
    except ImportError:
        print(
            "[compresslab] `setuptools-rust` not installed; skipping optional `compresslab.zipf_encoding` "
            "(install `setuptools-rust` and Rust toolchain if using DiffC).",
            file=sys.stderr,
        )
        return []

    return [
        RustExtension(
            f"{package_name}.zipf_encoding",
            path=str(cargo_toml),
            binding=Binding.PyO3,
        )
    ]


def _dedupe(items):
    return list(dict.fromkeys(items))


CORE_REQUIRES = [
    "torch==2.6.0",
    "torchvision==0.21.0",
    "lightning==2.5.1",
    "torchmetrics==1.8.1",
    "pytorch_msssim",
    "hydra-core",
    "omegaconf",
    "pydantic>=2.0",
    "PyYAML",
    "numpy",
    "scipy",
    "Pillow",
    "matplotlib",
    "rich==14.0.0",
    "colorlog",
    "tensorboard",
    "tqdm",
    # Dataset download utilities
    "py7zr",
    "kagglehub",
]

LOSSY_REQUIRES = [
    "einops",
    "vector_quantize_pytorch",
]

TRADITIONAL_REQUIRES = [
    "opencv-python",
]

DIFFC_REQUIRES = [
    "diffusers==0.35.1",
    "transformers==4.37.2",
    "accelerate",
    "pandas",
    "cupy-cuda12x",
    "setuptools-rust",
]

DIFFEIC_REQUIRES = [
    "transformers==4.37.2",
    "einops",
    "open-clip-torch==2.22.0",
    "openai-clip==1.0.1",
    "kornia",
]

STABLECODEC_REQUIRES = [
    "diffusers==0.35.1",
    "transformers==4.37.2",
    "einops",
    "peft==0.17.0",
]

GENERATIVE_REQUIRES = _dedupe(DIFFC_REQUIRES + DIFFEIC_REQUIRES + STABLECODEC_REQUIRES)

ALL_REQUIRES = _dedupe(
    LOSSY_REQUIRES + TRADITIONAL_REQUIRES + GENERATIVE_REQUIRES
)

extras_require = {
    "lossy": LOSSY_REQUIRES,
    "traditional": TRADITIONAL_REQUIRES,
    "diffc": DIFFC_REQUIRES,
    "diffeic": DIFFEIC_REQUIRES,
    "stablecodec": STABLECODEC_REQUIRES,
    "generative": GENERATIVE_REQUIRES,
    "all": ALL_REQUIRES,
}

setup_kwargs = dict(
    name=package_name,
    version=version,
    description="A PyTorch-based framework for deep-learning-based data compression research.",
    python_requires=">=3.9",
    packages=find_packages(include=[package_name, f"{package_name}.*"]),
    install_requires=CORE_REQUIRES,
    extras_require=extras_require,
    ext_modules=get_extensions(),
    cmdclass={"build_ext": build_ext},
)

rust_exts = get_rust_extensions()
if rust_exts:
    setup_kwargs["rust_extensions"] = rust_exts

setup(**setup_kwargs)
