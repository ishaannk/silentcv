"""Kaggle, CPU only: does the folder sandbox give the same scores as Docker?"""

import subprocess

COMMIT = "main"  # kaggle/submit.py puts the real commit here
script = f"""
set -e
git clone -q https://github.com/ishaannk/silentcv /root/silentcv
cd /root/silentcv && git checkout -q {COMMIT} && git log -1 --format='commit %H'
bash kaggle/setup_repo.sh
export PATH=/opt/tasks/bin:$PATH OMP_NUM_THREADS=1
export SILENTCV_TIME_SCALE=3
nproc; free -g | head -2; python --version
python scripts/check_tasks.py --backend folder --jobs 3 --save /kaggle/working/checks_kaggle.jsonl
"""
subprocess.run(["bash", "-c", script], check=True)
