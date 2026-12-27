"""Kaggle, two T4 GPUs: the difficulty gate. One open model, 3 attempts at each task."""

import subprocess
import sys

MODEL = "QuantTrio/Qwen3.6-35B-A3B-AWQ"
COMMON = ["--language-model-only", "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder",
          "--gpu-memory-utilization", "0.97", "--enforce-eager", "--max-num-batched-tokens", "2048"]  # fmt: skip
# The weights fill most of both cards, so little is left for conversations. Try the roomier setting first.
OPTIONS = [["--max-model-len", "65536", "--max-num-seqs", "3"], ["--max-model-len", "40960", "--max-num-seqs", "2"]]

subprocess.run(["git", "clone", "-q", "https://github.com/ishaannk/silentcv", "/root/silentcv"], check=True)
sys.path.insert(0, "/root/silentcv/kaggle")
import serve_model  # noqa: E402

serve_model.shell("cd /root/silentcv && git log -1 --format='commit %H' && bash kaggle/setup_repo.sh")
serve_model.save_as_we_go("gate")
serve_model.install()
server = None
for number, option in enumerate(OPTIONS):
    try:
        server = serve_model.start(MODEL, *serve_model.SPLIT, *COMMON, *option, log=f"/kaggle/working/vllm_{number}.log")
        print("serving with", option, flush=True)
        break
    except RuntimeError as problem:
        print(problem, option, flush=True)
if server is None:
    sys.exit("no setting worked")
try:
    # Three attempts at a time: the machine has four slow CPU cores and each attempt trains models.
    serve_model.shell(
        "cd /root/silentcv && export PATH=/opt/tasks/bin:$PATH SILENTCV_TIME_SCALE=3 OMP_NUM_THREADS=1 && "
        f"python -m silentcv.run --name gate --model {MODEL} --url {serve_model.URL}/v1 --backend folder "
        "--attempts 3 --jobs 3 --turns 40 --max-tokens 8192 --yes"
    )
finally:
    server.terminate()
