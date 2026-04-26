# TRELLIS.2 Docker for DGX Spark and ARM64

This repository is a Docker wrapper for running
[Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2), an image-to-3D
reconstruction and generation project.

The Dockerfile clones the real TRELLIS.2 project during the image build. This
repo does not replace TRELLIS.2; it packages the Linux/CUDA environment needed
to run it.

## Why this Docker exists

DGX Spark uses NVIDIA GB10 / Blackwell hardware on ARM64 (`aarch64`). A Docker
image that works on an `x86_64` workstation can still fail on DGX Spark because
some CUDA Python packages compile or JIT kernels differently on the live GPU.

The main fix in this Dockerfile is compatibility with:

- `linux/amd64` hosts such as a normal x86_64 Linux machine or Docker Desktop
  on Windows.
- `linux/arm64` hosts such as DGX Spark.
- Blackwell GPUs, including `sm_120` and DGX Spark's `sm_121`.

In plain terms: this image pins a CUDA/PyTorch/Triton stack that can build and
run TRELLIS.2 CUDA extensions without hitting the DGX Spark `sm_121a` Triton
LLVM error.

Important details:

- Base image: `nvidia/cuda:12.9.1-cudnn-devel-ubuntu22.04`
- PyTorch: `torch==2.7.1` with CUDA 12.8 wheels
- Triton: replaced with PyTorch nightly `pytorch-triton` because the stock
  Triton packaged with torch 2.7.1 does not understand `sm_121a`
- Flash Attention: built from source
- FlexGEMM: installed without letting it pull the old standard `triton` package
  back into the environment

## Build

Default local build:

```bash
./build.sh
```

On Windows:

```bat
build.bat
```

The default image name is `trellis2`. Override it with `IMAGE`:

```bash
IMAGE=trellis2-spark ./build.sh
```

```bat
set IMAGE=trellis2-spark
build.bat
```

Build on the machine where you want to run the image. Docker will use the host
architecture automatically. On DGX Spark that means ARM64. On a normal
x86_64 machine that means amd64.

## Run

Start the container:

```bash
./launch.sh
```

On Windows:

```bat
launch.bat
```

Launching the Docker image brings you into the container shell. To start the
Gradio web interface, run this inside the container:

```bash
python app.py
```

Then open:

```text
http://localhost:7860
```

The launch scripts mount your Hugging Face cache and pass `HF_TOKEN` through if
it is set on the host. TRELLIS.2 downloads its model weights from Hugging Face
on first use.

## Notes

- The upstream TRELLIS.2 README remains the source of truth for model usage:
  <https://github.com/microsoft/TRELLIS.2>
- The TRELLIS.2 model card is here:
  <https://huggingface.co/microsoft/TRELLIS.2-4B>
