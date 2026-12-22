# Linux CPU environment for the first LIBERO policy run. The build takes
# only this file as input, never the repository or the host environment.
FROM python:3.12-slim-bookworm
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled \
    HOME=/cache HF_HOME=/cache/hf LIBERO_CONFIG_PATH=/cache/libero \
    MPLCONFIGDIR=/cache/matplotlib NUMBA_CACHE_DIR=/cache/numba
RUN apt-get update && apt-get install -y --no-install-recommends \
    libosmesa6 libgl1 libglu1-mesa libglfw3 libglib2.0-0 libgomp1 ffmpeg gcc g++ \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu'
RUN python -m pip install 'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu' \
    'lerobot[libero,smolvla]==0.7.1' 'hf-libero==0.1.6' 'mujoco==3.3.7' \
    'numpy==2.2.6' 'setuptools==80.9.0' 'torchcodec==0.11.0' \
    'opencv-python==4.12.0.88' 'opencv-python-headless==4.12.0.88' \
    'pyopengl==3.1.10' h5py && python -m pip check
WORKDIR /tmp
