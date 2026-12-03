#!/bin/zsh
# LatentSync 1.6 runtime for oMLX Meeting Workbench (Apple Silicon, PyTorch MPS).
# Usage: setup_latentsync.sh [target dir]   (default: /Volumes/T7 Shield/latentsync)
set -euo pipefail
TARGET="${1:-/Volumes/T7 Shield/latentsync}"
COMMIT=a229c39
PY=${PYTHON:-/opt/homebrew/bin/python3.11}
mkdir -p "$TARGET"; cd "$TARGET"
[ -d code ] || git clone -q https://github.com/bytedance/LatentSync.git code
git -C code fetch -q --depth 50 origin main || true
git -C code checkout -q $COMMIT
[ -x venv/bin/python ] || "$PY" -m venv venv
venv/bin/pip install -q --upgrade pip wheel setuptools cython
venv/bin/pip install -q torch==2.5.1 torchvision==0.20.1 diffusers==0.32.2 transformers==4.48.0 \
  accelerate==0.26.1 einops==0.7.0 omegaconf==2.3.0 opencv-python==4.9.0.80 python_speech_features==0.6 \
  librosa==0.10.1 ffmpeg-python==0.2.0 imageio==2.34.2 imageio-ffmpeg==0.5.1 huggingface-hub==0.30.2 \
  numpy==1.26.4 kornia==0.8.0 onnxruntime==1.21.0 DeepCache==0.1.1 soundfile scipy tqdm matplotlib
# insightface pulls packages that need NumPy 2; keep the versions LatentSync was built with.
venv/bin/pip install -q insightface==0.7.3 numpy==1.26.4 opencv-python-headless==4.9.0.80 \
  scikit-image==0.24.0 ml-dtypes==0.4.1 onnx==1.16.2 imageio==2.34.2
mkdir -p checkpoints
venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
for f in ('latentsync_unet.pt', 'whisper/tiny.pt'):
    hf_hub_download('ByteDance/LatentSync-1.6', f, local_dir='checkpoints')
snapshot_download('stabilityai/sd-vae-ft-mse', local_dir='checkpoints/sd-vae-ft-mse',
                  allow_patterns=['config.json', '*.safetensors'])
from insightface.app import FaceAnalysis   # downloads the face detector (buffalo_l) once
FaceAnalysis(allowed_modules=['detection', 'landmark_2d_106'], root='checkpoints/auxiliary',
             providers=['CPUExecutionProvider'])
PY
echo SETUP_OK

