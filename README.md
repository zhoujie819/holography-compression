# Compression-aware hologram generation

Evaluation-only package for CDHNet. Training code and datasets are not included.

## Installation

Use Python 3.10 and a CUDA-capable GPU.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

Install FFmpeg with libx265 for HEVC. For VVC, install Git, CMake and a C++ compiler, then run `python build_codecs.py --jobs 4`.

## Evaluation

Compare baseline and ours on the butterfly and car in `examples/`:

```bash
python evaluate.py --model cdhnet_1920x1072 --qps 22 --codecs hevc --output runs/demo --save-images
```

- 4K: `--model cdhnet_3840x2160`; VVC: `--codecs vvc`.
- Custom PNG folder: `--input data/DIV2K/valid`.
- RD/BD evaluation: `--qps 12 17 22 27 32 37 42`. A single QP cannot provide BD-rate.
- Video: `--mode video --input data/uvg_frames`, with ordered PNGs in one subfolder per sequence. UVG conversion: `python prepare_uvg.py --help`.

Outputs include PSNR, bpp and bitstreams. `--save-images` also saves reconstruction arrays and images. Use a new output directory for each run.

## Weights

`weights/` includes models at 1920 × 1072 and 3840 × 2160 pixels. Use `baseline` as the reference model and `ours` to evaluate the proposed method. Optical settings are in `configs/`.

Run `python verify_package.py` to check package integrity. Small numerical differences may occur across runs or environments. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution, licenses and example-image restrictions.
