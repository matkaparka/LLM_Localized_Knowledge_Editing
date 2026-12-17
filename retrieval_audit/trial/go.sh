#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ipm
trap 'echo "ERROR at $LINENO"; date -u > setup.failed' ERR
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 UV_CONCURRENT_DOWNLOADS=14 UV_HTTP_TIMEOUT=140
command -v uv >/dev/null || python3 -m pip install -q uv
[ -x /workspace/venv/bin/python ] || uv venv --python 3.12 /workspace/venv
. /workspace/venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.0
uv pip install transformers==5.20.2 tokenizers==0.23.3 safetensors==0.8.0 huggingface-hub==2.4.0 hf-xet==1.8.0 numpy==2.5.4 jinja2==3.1.6 pyyaml==6.0.3 regex==2026.9.29 tqdm==4.70.1 packaging==26.3 filelock==4.2.7 fsspec==2026.9.0
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HUB_DOWNLOAD_TIMEOUT=180
python -B -u run.py
tar -czf /workspace/P20result.tgz outputs
sha256sum /workspace/P20result.tgz
date -u > done
