#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/root/miniconda3/bin:$PATH"
export HF_HOME="$PWD/cache"
export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export PYTHONUNBUFFERED=1

exec 9>run.lock
flock -n 9
if [[ -f finished ]]; then
    echo "Pilot already complete."
    exit 0
fi

printf 'setup\n' > stage
mkdir -p logs
if [[ ! -x .venv/bin/python ]]; then
    python -m venv --system-site-packages .venv
fi
py=.venv/bin/python
if [[ ! -f logs/dependencies-ready ]]; then
    "$py" -m pip install --no-cache-dir -r requirements.txt
    "$py" -m pip freeze > logs/environment.txt
    touch logs/dependencies-ready
fi

if [[ ! -s train_text_to_image_lora.py ]]; then
    curl -fL --retry 3 --connect-timeout 10 -o train_text_to_image_lora.py.part \
        'https://raw.githubusercontent.com/huggingface/diffusers/v0.35.2/examples/text_to_image/train_text_to_image_lora.py'
    mv train_text_to_image_lora.py.part train_text_to_image_lora.py
fi

printf 'model\n' > stage
"$py" pilot.py download

printf 'training\n' > stage
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,nounits -l 2 > logs/gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
"$py" pilot.py train

printf 'generation\n' > stage
"$py" pilot.py generate
printf 'complete\n' > stage
touch finished
