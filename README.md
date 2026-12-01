# CompressLab

> ❗ **Experimental Project**: This is currently an experimental codebase. The implementations and configurations here do **not** represent official or final benchmarked performance.

A PyTorch-based framework for deep-learning-based image and video compression research, powered by **PyTorch Lightning**, **Hydra + OmegaConf**, and **Pydantic v2**.

### Installation

```shell
conda create -n compresslab python=3.10
conda activate compresslab

# Install core framework (includes C++ rANS extensions and dataset download utilities)
pip install -e .

# Install ALL dependencies (lossy + traditional + generative + video)
pip install -e ".[all]"

# Or install only what you need by category:
pip install -e ".[lossy]"        # Lossy image compression (CompressAI / ChARM / ELIC / TCM / MLIC++ / QARV / DCAE / HPCM)
pip install -e ".[traditional]"  # Traditional codecs (JPEG / WebP / JPEG2000 / BPG / HM / VTM)
pip install -e ".[generative]"   # All generative image compression models
pip install -e ".[stablecodec]"  # StableCodec only
pip install -e ".[diffc]"        # DiffC only (requires Rust/Cargo for zipf_encoding)
```

> Note: The Rust extension (`compresslab.zipf_encoding`, required only by `DiffC`) is built automatically when `cargo` and `setuptools-rust` are available, and skipped otherwise (`COMPRESSLAB_BUILD_RUST=0` forces skipping).

### How to Use

List all registered datasets and codecs:
```shell
python run.py --list
```

Train or evaluate using an experiment config under `config/experiment/`. Any field can be overridden from the CLI via Hydra syntax:
```shell
# Run image benchmark experiment
python run.py +experiment=image_bench

# Switch modular loss preset or weights from CLI (config/loss/*.yaml)
python run.py +experiment=image_bench loss=ms_ssim loss.ms_ssim.weight=8.73
python run.py +experiment=image_bench loss=perceptual loss.lpips.weight=0.02

# Switch evaluation mode between real entropy coding ("compress") and theoretical likelihoods ("forward")
python run.py +experiment=test/dcae test.mode=forward
python run.py +experiment=test/dcvc_rt test.mode=compress

# Customize evaluation metrics from CLI (supports psnr, psnr_y, psnr_yuv, mae, ssim, ms_ssim, ms_ssim_db, lpips, dists, fid, kid, etc.)
python run.py +experiment=test/tcm 'test.metrics=[bpp,psnr,ms_ssim,lpips,fid]'
```

Official CompressAI pretrained weights are supported out of the box:
```shell
# Evaluate a single model with official CompressAI MSE weights
python run.py +experiment=test/factorized_prior

# Switch to official MS-SSIM weights on selected quality levels (serial sweep)
python run.py +experiment=test/factorized_prior models.factorized_prior.pretrained.metric=ms-ssim 'models.factorized_prior.sweep={"pretrained.quality":[1,3,5]}'

# Evaluate all 6 official CompressAI models together
python run.py +experiment=compressai_official_eval
```

Monitor training with TensorBoard:
```shell
tensorboard --logdir output
```

### Dataset Preparation

`dataset/download.py` automatically downloads and extracts supported datasets with resume support:
```shell
python dataset/download.py --list
python dataset/download.py --dataset CLIC2020_professional_val
```

Supported datasets: `Vimeo90k` (triplet / septuplet), `DIV2K` (train / val), `Flickr2K`, `CLIC2020` (professional / mobile), `CLIC2022_test`, `COCO2017_val`, `Tecnick` (40 / 100), `UVG`, and `Kodak` (included in the repository).

### Available Models & References

#### Lossy Image Compression
- **FactorizedPrior** — *End-to-end Optimized Image Compression* (ICLR 2017) | [Paper](https://arxiv.org/abs/1611.01704) | [GitHub (CompressAI)](https://github.com/InterDigitalInc/CompressAI)
- **ScaleHyperprior** — *Variational Image Compression with a Scale Hyperprior* (ICLR 2018) | [Paper](https://arxiv.org/abs/1802.01436) | [GitHub (CompressAI)](https://github.com/InterDigitalInc/CompressAI)
- **MeanScaleHyperprior / JointAutoregressiveHierarchicalPriors (MBT2018)** — *Joint Autoregressive and Hierarchical Priors for Learned Image Compression* (NeurIPS 2018) | [Paper](https://arxiv.org/abs/1809.02736) | [GitHub (CompressAI)](https://github.com/InterDigitalInc/CompressAI)
- **Cheng2020 (Anchor / Attention)** — *Learned Image Compression with Discretized Gaussian Mixture Likelihoods and Attention Modules* (CVPR 2020) | [Paper](https://arxiv.org/abs/2001.01568) | [GitHub (CompressAI)](https://github.com/InterDigitalInc/CompressAI)
- **Cheng2020AnchorCheckerboard** — *Checkerboard Context Model for Efficient Learned Image Compression* (CVPR 2021) | [Paper](https://arxiv.org/abs/2103.15306) | [GitHub (CompressAI)](https://github.com/InterDigitalInc/CompressAI)
- **ChARM / ChARM_wo_LRP** — *Channel-wise Autoregressive Entropy Models for Learned Image Compression* (ICIP 2020) | [Paper](https://arxiv.org/abs/2007.08739) | [GitHub](https://github.com/tensorflow/compression) ([PyTorch Ref](https://github.com/tokkiwa/minnen2020))
- **ELIC / Elic2022Official / Elic2022Chandelier** — *ELIC: Efficient Learned Image Compression with Unevenly Grouped Space-Channel Contextual Adaptive Coding* (CVPR 2022) | [Paper](https://arxiv.org/abs/2203.10886) | [GitHub](https://github.com/JiangWeibeta/ELIC)
- **TCM (LIC-TCM)** — *Learned Image Compression with Mixed Transformer-CNN Architectures* (CVPR 2023) | [Paper](https://arxiv.org/abs/2303.14978) | [GitHub](https://github.com/jmliu206/LIC_TCM)
- **MLIC++** — *MLIC++: Linear Complexity Multi-Reference Entropy Modeling for Learned Image Compression* (ICML 2023 Workshop) | [Paper](https://arxiv.org/abs/2307.15421) | [GitHub](https://github.com/JiangWeibeta/MLIC)
- **QARV** — *QARV: Quantization-Aware ResNet VAE for Lossy Image Compression* (IEEE TPAMI 2023) | [Paper](https://arxiv.org/abs/2302.08899) | [GitHub](https://github.com/duanzhiihao/lossy-vae)
- **DCAE** — *Learned Image Compression with Dictionary-based Entropy Model* (CVPR 2025) | [Paper](https://arxiv.org/abs/2504.00496) | [GitHub](https://github.com/LabShuHangGU/DCAE)
- **HPCM** — *Learned Image Compression with Hierarchical Progressive Context Modeling* (ICCV 2025) | [Paper](https://arxiv.org/abs/2507.19125) | [GitHub](https://github.com/lyq133/LIC-HPCM)

#### Traditional Image Codecs
- **JPEG** / **WebP** / **JPEG2000** (Pillow), **BPG** (`bpgenc`/`bpgdec`), **HM** (HEVC), **VTM** (VVC)

#### Generative Image Compression (Evaluation)
- **DiffC** — *Lossy Compression with Pretrained Diffusion Models* (ICLR 2025) / *Lossy Compression with Gaussian Diffusion* (ICLR 2022) | [Paper (2025)](https://arxiv.org/abs/2501.09815) / [Paper (2022)](https://arxiv.org/abs/2206.08889) | [GitHub](https://github.com/JeremyIV/diffc)
- **DiffEIC** — *Towards Extreme Image Compression with Latent Feature Guidance and Diffusion Prior* (IEEE TCSVT 2024) | [Paper](https://arxiv.org/abs/2404.18820) | [GitHub](https://github.com/huai-chang/DiffEIC)
- **StableCodec** — *StableCodec: Taming One-Step Diffusion for Extreme Image Compression* (ICCV 2025) | [Paper](https://arxiv.org/abs/2506.21977) | [GitHub](https://github.com/LuizScarlet/StableCodec)
- **AEIC (AEIC-ME / AEIC-SE)** — *Ultra-Low Bitrate Perceptual Image Compression with Shallow Encoder* (CVPR 2026) | [Paper](https://arxiv.org/abs/2512.12229) | [GitHub](https://github.com/LuizScarlet/AEIC)
- **DiT-IC** — *Aligned Diffusion Transformer for Efficient Image Compression* (CVPR 2026) | [Paper](https://arxiv.org/abs/2603.13162) | [GitHub](https://github.com/Eric-qi/DiT-IC)

#### Neural Video Compression
- **DCVC-RT** — *Towards Practical Real-Time Neural Video Compression* (CVPR 2025) | [Paper](https://arxiv.org/abs/2502.20762) | [GitHub](https://github.com/microsoft/DCVC)
- **DCVC-UF** — *Ultra-Fast Neural Video Compression* (CVPR 2026) | [Paper](https://arxiv.org/abs/2606.04410) | [GitHub](https://github.com/microsoft/DCVC)

### Infrastructure & Dataset Links
- [PyTorch Lightning](https://lightning.ai)
- [Hydra](https://hydra.cc)
- [CompressAI](https://github.com/InterDigitalInc/CompressAI) ([Paper](https://arxiv.org/abs/2011.03029))
- [CLIC](https://www.compression.cc/)
- [UVG](https://ultravideo.fi)
- [Kodak](https://r0k.us/graphics/kodak/)
