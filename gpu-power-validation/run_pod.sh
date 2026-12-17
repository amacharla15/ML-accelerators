#!/bin/bash
# Build and run everything on one NVIDIA GPU (RunPod or a local Linux box). About 15 minutes.
set -e
cd "$(dirname "$0")"
SECS=${SECS:-60}

if [ ! -x .venv/bin/pip ]; then
  rm -rf .venv
  python3 -m venv .venv || { echo "python venv is missing; run: apt-get install -y python3-venv"; exit 1; }
  .venv/bin/pip install -q nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-ml-py matplotlib
fi
# a system nvcc matches the pod's driver; the pip one (CUDA 13) needs driver 580 or newer
NVCC=$(command -v nvcc || echo .venv/bin/nvcc)
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
$NVCC --version | tail -1
$NVCC -O2 -std=c++17 -fmad=false -Xcompiler -Wall,-Wextra,-ffp-contract=off -arch=native -o gpu_tests gpu_tests.cu

PY=.venv/bin/python
$PY run.py --seconds 2 --tests fma          # quick smoke test
$PY run.py --inject --seconds 5 || echo "WARNING: a test missed the injected bit"
$PY run.py --seconds $SECS                  # the real run, writes summary.json
$PY run.py --sensor-check                   # how often power updates, plus the 2 ms to 2 s pulse sweep
for f in results/*/*.csv; do $PY plot.py "$f"; done
tar czf results.tgz results
echo "send back results.tgz"
