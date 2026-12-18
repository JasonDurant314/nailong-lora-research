#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/nailong-progressive
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONUNBUFFERED=1
export HF_HOME="$PWD/cache"
export HF_HUB_DISABLE_XET=1
exec 9>run.lock
flock -n 9
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "failed:setup-or-run\n" > stage; fi' EXIT
printf 'setup\n' > stage
if [ ! -x .venv/bin/python ]; then
    python -m venv --system-site-packages .venv
fi
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python -m pip freeze > environment.txt
printf 'download\n' > stage
source /etc/network_turbo >/dev/null
.venv/bin/python download_base.py
.venv/bin/python run_curriculum.py run
sync
tar -I 'gzip -1' -cf results.tar.gz.part results plan.json metadata.jsonl trainer.py run_curriculum.py logs environment.txt job.log
mv results.tar.gz.part results.tar.gz
sha256sum results.tar.gz > results.sha256
