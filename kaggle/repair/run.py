"""Kaggle, two T4 GPUs: the main Repair evaluation. One open model, 3 attempts at each task."""

import subprocess
import sys

COMMIT = "main"  # kaggle/submit.py puts the real commit here
PART = ""  # and the name of one of these parts here
FIRST, SECOND = "gauge-reader xray-triage cell-masks part-finder", "gesture-clips shelf-detector leaf-doctor trap-cameras"
QWEN35, CODER = "QuantTrio/Qwen3.6-35B-A3B-AWQ", "QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ"
# A session ends after 12 hours. The first model needs about 16 hours for all tasks, so it has two parts.
PARTS = {
    "qwen35b-1": (QWEN35, FIRST),
    "qwen35b-2": (QWEN35, SECOND),
    "coder30b": (CODER, f"{FIRST} {SECOND}"),
}
# Both models get the same context and the same number of requests at a time.
COMMON = ["--tool-call-parser", "qwen3_coder", "--enforce-eager", "--max-num-batched-tokens", "2048", "--max-model-len", "40960",
          "--max-num-seqs", "2", "--gpu-memory-utilization", "0.97"]  # fmt: skip
SPECIAL = {QWEN35: ["--language-model-only", "--reasoning-parser", "qwen3"], CODER: []}
STARTS = 3  # the first start on a new machine needs about 0.5 GB more per card and can fail. Later ones fit.

model, tasks = PARTS[PART]
subprocess.run(["git", "clone", "-q", "https://github.com/ishaannk/silentcv", "/root/silentcv"], check=True)
subprocess.run(["git", "checkout", "-q", COMMIT], cwd="/root/silentcv", check=True)
sys.path.insert(0, "/root/silentcv/kaggle")
import serve_model  # noqa: E402

serve_model.shell("cd /root/silentcv && git log -1 --format='commit %H' && bash kaggle/setup_repo.sh")
serve_model.save_as_we_go("repair")
serve_model.install()

for number in range(STARTS):
    try:
        log = f"/kaggle/working/vllm_{number}.log"
        server = serve_model.start(model, *serve_model.SPLIT, *COMMON, *SPECIAL[model], log=log)
        break
    except RuntimeError as problem:
        print(problem, number, flush=True)
else:
    sys.exit("the server never started")
try:
    # Three attempts at a time: the machine has four slow CPU cores and each attempt trains models.
    serve_model.shell(
        "cd /root/silentcv && export PATH=/opt/tasks/bin:$PATH SILENTCV_TIME_SCALE=3 OMP_NUM_THREADS=1 && "
        f"python -m silentcv.run --name repair --model {model} --url {serve_model.URL}/v1 --backend folder "
        f"--attempts 3 --jobs 3 --turns 40 --max-tokens 8192 --yes {tasks}"
    )
finally:
    server.terminate()
    server.wait()
