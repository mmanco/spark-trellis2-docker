# Trellis.2 image for Blackwell GPUs (RTX 50-series sm_120, DGX Spark GB10
# sm_121). Notes:
#   * CUDA 12.9 base: needed so nvcc/ptxas know sm_121a. CUDA 12.8's LLVM
#     NVPTX backend doesn't recognize sm_121a, which flash-attn 2.8.x emits
#     unconditionally for Spark builds.
#   * TORCH_CUDA_ARCH_LIST targets 10.0 + 12.0+PTX. PyTorch 2.7.1's arch
#     table doesn't know 12.1, so Spark (sm_121) is reached via PTX JIT from
#     sm_120 at load time for anything we compile here.
#   * Conda env + PyTorch (cu128) are installed manually; setup.sh runs WITHOUT
#     --new-env so it reuses that env instead of pulling torch 2.6.0+cu124.
#   * --flash-attn is dropped from setup.sh (that path pins 2.7.3 prebuilt
#     against torch 2.6+cu124, ABI-incompatible with torch 2.7+cu128, and
#     2.7.3 predates sm_120/sm_121 support). flash-attn 2.8.3 is compiled
#     from source below.
#   * Triton shipped with torch 2.7.1 is 3.3.x. Its bundled LLVM NVPTX
#     backend does not recognize sm_121a, so any Triton-JIT'd kernel on DGX
#     Spark fails with:
#         'sm_121a' is not a recognized processor for this target
#         LLVM ERROR: Cannot select: intrinsic %llvm.nvvm.cp.async.commit.group
#     Fix: after all dependency installs, remove the standard `triton`
#     distribution and force-install the PyTorch nightly `pytorch-triton`
#     wheel (cu128), which carries the sm_121a LLVM patches. Also point
#     Triton's ptxas invocation at the CUDA 12.9 ptxas via TRITON_PTXAS_PATH.
#     No-op on sm_120 hosts (Triton only JITs for the live GPU arch).
FROM nvidia/cuda:12.9.1-cudnn-devel-ubuntu22.04

ARG PYTORCH_TRITON_VERSION=3.6.0+git8fedd49b

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda-12.9 \
    PATH=/opt/conda/bin:/usr/local/cuda-12.9/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:$LD_LIBRARY_PATH \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;10.0;12.0+PTX" \
    TRITON_PTXAS_PATH=/usr/local/cuda-12.9/bin/ptxas \
    PYTHONUNBUFFERED=1

# System dependencies for building the Trellis.2 extensions and utilities.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        git-lfs \
        wget \
        curl \
        ca-certificates \
        build-essential \
        cmake \
        ninja-build \
        pkg-config \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libegl1 \
        libgles2 \
        libglu1-mesa \
        libglfw3 \
        libglew-dev \
        libosmesa6-dev \
        libxi-dev \
        libxinerama-dev \
        libxcursor-dev \
        libxrandr-dev \
        ffmpeg \
        unzip \
    && rm -rf /var/lib/apt/lists/* \
    && git lfs install

# Install Miniconda. Pick the installer matching the build platform; DGX Spark
# is aarch64.
RUN set -eux; \
    case "$(uname -m)" in \
        x86_64)  MC_ARCH=x86_64 ;; \
        aarch64) MC_ARCH=aarch64 ;; \
        *) echo "Unsupported arch: $(uname -m)" >&2; exit 1 ;; \
    esac; \
    wget -qO /tmp/miniconda.sh \
        "https://repo.anaconda.com/miniconda/Miniconda3-py310_24.7.1-0-Linux-${MC_ARCH}.sh" \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh \
    && /opt/conda/bin/conda config --set always_yes yes --set changeps1 no \
    && /opt/conda/bin/conda clean -afy

SHELL ["/bin/bash", "-lc"]

WORKDIR /workspace

# setup.sh uses `command -v nvidia-smi` to choose the CUDA code path. The CUDA
# dev image does not ship `nvidia-smi` (it comes from the host driver at run
# time), and `docker build` has no GPU access anyway. A stub on PATH satisfies
# the check; extension compiles target archs from TORCH_CUDA_ARCH_LIST above.
RUN printf '#!/bin/sh\nexit 0\n' > /usr/local/bin/nvidia-smi \
    && chmod +x /usr/local/bin/nvidia-smi

# Ensure /usr/local/cuda exists as a symlink to the versioned directory.
# torch._find_cuda_home() falls back to `/usr/local/cuda` when CUDA_HOME
# env var and `nvcc` on PATH both come up empty. The aarch64 variant of the
# nvidia/cuda:12.9.1 image does not include this symlink by default (the
# x86_64 variant does), which is why o-voxel's CUDAExtension build fails on
# DGX Spark but not on RTX 50 Windows hosts with an otherwise identical env.
RUN ln -sfn /usr/local/cuda-12.9 /usr/local/cuda

# Create the trellis2 conda env + install PyTorch 2.7.x with cu128 so Blackwell
# kernels are available. setup.sh --basic etc. will reuse this env.
RUN source /opt/conda/etc/profile.d/conda.sh \
    && conda create -n trellis2 python=3.10 pip -y \
    && conda activate trellis2 \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        torch==2.7.1 torchvision==0.22.1 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && conda clean -afy

# Clone Trellis.2 with submodules.
RUN git clone -b main --recursive https://github.com/microsoft/TRELLIS.2.git /workspace/TRELLIS.2

WORKDIR /workspace/TRELLIS.2

# Run Trellis.2 setup inside the pre-built env (no --new-env, no --flash-attn,
# no --flexgemm). FlexGEMM is installed in the next layer with --no-deps;
# its pyproject depends on the standard `triton` package, which would undo
# the pytorch-triton replacement needed for DGX Spark.
# Re-export CUDA env vars explicitly: on aarch64, something between the
# Dockerfile ENV and the pip build subprocess (login-shell profile scripts in
# the nvidia/cuda aarch64 image, or conda activate's own hooks) was stripping
# CUDA_HOME/PATH, causing torch.utils.cpp_extension to raise "CUDA_HOME is
# not set" when compiling o-voxel. The diag line fails the build early with
# a legible torch-side view if CUDA_HOME is still missing after the re-export.
RUN source /opt/conda/etc/profile.d/conda.sh \
    && conda activate trellis2 \
    && export CUDA_HOME=/usr/local/cuda-12.9 \
    && export PATH=/usr/local/cuda-12.9/bin:$PATH \
    && export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:$LD_LIBRARY_PATH \
    && python -c "import os, torch.utils.cpp_extension as E; \
        print(f'[diag] CUDA_HOME env={os.environ.get(\"CUDA_HOME\")!r} torch.CUDA_HOME={E.CUDA_HOME!r} nvcc={os.popen(\"which nvcc\").read().strip()!r}'); \
        assert E.CUDA_HOME, 'torch cannot locate CUDA toolkit'" \
    && . ./setup.sh --basic --nvdiffrast --nvdiffrec --cumesh --o-voxel

# Install FlexGEMM without dependency resolution. The package imports the
# `triton` module at runtime, but its declared dependency is the standard
# PyPI `triton` distribution. We provide that module via pytorch-triton below.
RUN source /opt/conda/etc/profile.d/conda.sh \
    && conda activate trellis2 \
    && export CUDA_HOME=/usr/local/cuda-12.9 \
    && export PATH=/usr/local/cuda-12.9/bin:$PATH \
    && export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:$LD_LIBRARY_PATH \
    && mkdir -p /tmp/extensions \
    && git clone https://github.com/JeffreyXiang/FlexGEMM.git /tmp/extensions/FlexGEMM --recursive \
    && pip install /tmp/extensions/FlexGEMM --no-build-isolation --no-deps

# Pin transformers: DINOv3ViTModel internals (.layer) were refactored after
# 4.56, which breaks TRELLIS.2's direct attribute access.
RUN source /opt/conda/etc/profile.d/conda.sh \
    && conda activate trellis2 \
    && pip install --no-cache-dir transformers==4.56.0

# flash-attn: compile from source against torch 2.7.1+cu128. setup.sh pins
# 2.7.3 prebuilt for torch 2.6+cu124 (ABI-incompatible), and 2.8.x is the
# first release with sm_120 (RTX 5090) / sm_121 (GB10) support anyway.
# Slow (~20 min). Cap MAX_JOBS to avoid OOM during nvcc compile.
RUN source /opt/conda/etc/profile.d/conda.sh \
    && conda activate trellis2 \
    && MAX_JOBS=4 pip install --no-cache-dir --no-build-isolation \
        flash-attn==2.8.3

# Final Triton repair for DGX Spark. torch 2.7.1+cu128 installs standard
# triton 3.3.1 on x86_64, and some dependencies can pull it back in later.
# Uninstall both distribution names, then reinstall pytorch-triton so the
# importable `triton` module is written by the PyTorch nightly wheel. --no-deps
# is critical: pytorch-triton nightly declares a torch nightly dependency, and
# allowing that upgrade can break the CUDAExtension builds above.
RUN source /opt/conda/etc/profile.d/conda.sh \
    && conda activate trellis2 \
    && (pip uninstall -y triton pytorch-triton || true) \
    && pip install --no-cache-dir --pre --no-deps \
        --index-url https://download.pytorch.org/whl/nightly/cu128 \
        "pytorch-triton==${PYTORCH_TRITON_VERSION}" \
    && python -c "import importlib.metadata as m, torch, triton; \
        assert torch.__version__.startswith('2.7.'), f'torch clobbered: {torch.__version__}'; \
        assert m.version('pytorch-triton'), 'pytorch-triton is not installed'; \
        std_triton = [d.version for d in m.distributions() if (d.metadata.get('Name') or '').lower() == 'triton']; \
        assert not std_triton, f'standard triton distribution still installed: {std_triton}'; \
        print(f'torch {torch.__version__}, triton module {triton.__version__}, pytorch-triton {m.version(\"pytorch-triton\")}')"

# Auto-activate the trellis2 env for interactive shells and CMD.
RUN echo "source /opt/conda/etc/profile.d/conda.sh && conda activate trellis2" >> /root/.bashrc

ENV CONDA_DEFAULT_ENV=trellis2 \
    PATH=/opt/conda/envs/trellis2/bin:$PATH

CMD ["/bin/bash", "-l"]
