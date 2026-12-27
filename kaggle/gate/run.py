"""Kaggle, two T4 GPUs: the difficulty gate. One open model, 3 attempts at each task."""

import subprocess
import sys

MODEL = "QuantTrio/Qwen3.6-35B-A3B-AWQ"
SERVER = ["--max-model-len", "65536", "--max-num-seqs", "4", "--language-model-only",
          "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder"]  # fmt: skip

subprocess.run(["git", "clone", "-q", "https://github.com/ishaannk/silentcv", "/root/silentcv"], check=True)
sys.path.insert(0, "/root/silentcv/kaggle")
import serve_model  # noqa: E402

serve_model.shell("cd /root/silentcv && git log -1 --format='commit %H' && bash kaggle/setup_repo.sh")
serve_model.install()
server = serve_model.start(MODEL, *SERVER)
try:
    # Three attempts at a time: the machine has four slow CPU cores and each attempt trains models.
    serve_model.shell(
        "cd /root/silentcv && export PATH=/opt/tasks/bin:$PATH SILENTCV_TIME_SCALE=3 OMP_NUM_THREADS=1 && "
        f"python -m silentcv.run --name gate --model {MODEL} --url {serve_model.URL}/v1 --backend folder "
        "--attempts 3 --jobs 3 --turns 40 --max-tokens 8192 --yes"
    )
finally:
    server.terminate()
    serve_model.shell("cp -r /root/silentcv/results/gate /root/silentcv/cache /kaggle/working/ || true")
