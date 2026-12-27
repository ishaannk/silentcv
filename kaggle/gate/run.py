"""Kaggle, two T4 GPUs: the difficulty gate. Two open models, 3 attempts at each task."""

import subprocess
import sys

COMMIT = "main"  # kaggle/submit.py puts the real commit here
QWEN = ["--language-model-only", "--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder"]
# Per model: common flags, then settings to try in this order until one fits into memory.
MODELS = {
    "QuantTrio/Qwen3.6-35B-A3B-AWQ": (
        [*QWEN, "--enforce-eager", "--max-num-batched-tokens", "2048"],
        [
            ["--max-model-len", "65536", "--max-num-seqs", "3", "--gpu-memory-utilization", "0.97"],
            ["--max-model-len", "40960", "--max-num-seqs", "2", "--gpu-memory-utilization", "0.97"],
            ["--max-model-len", "32768", "--max-num-seqs", "1", "--gpu-memory-utilization", "0.96"],
        ],
    ),
    "cyankiwi/Qwen3.8-27B-AWQ-INT4": (
        QWEN,
        [
            ["--max-model-len", "65536", "--max-num-seqs", "3", "--gpu-memory-utilization", "0.94"],
            ["--max-model-len", "40960", "--max-num-seqs", "2", "--gpu-memory-utilization", "0.96", "--enforce-eager"],
        ],
    ),
}

subprocess.run(["git", "clone", "-q", "https://github.com/ishaannk/silentcv", "/root/silentcv"], check=True)
subprocess.run(["git", "checkout", "-q", COMMIT], cwd="/root/silentcv", check=True)
sys.path.insert(0, "/root/silentcv/kaggle")
import serve_model  # noqa: E402

serve_model.shell("cd /root/silentcv && git log -1 --format='commit %H' && bash kaggle/setup_repo.sh")
serve_model.save_as_we_go("gate")
serve_model.install()


def start(model, common, settings):
    short = model.split("/")[1]
    for number, setting in enumerate(settings):
        log = f"/kaggle/working/vllm_{short}_{number}.log"
        try:
            server = serve_model.start(model, *serve_model.SPLIT, *common, *setting, log=log)
            print("serving", model, "with", setting, flush=True)
            return server
        except RuntimeError as problem:
            print(problem, model, setting, flush=True)
    return None


failed = []
for model, (common, settings) in MODELS.items():
    server = start(model, common, settings)
    if server is None:
        failed.append(model)
        continue
    try:
        # Three attempts at a time: the machine has four slow CPU cores and each attempt trains models.
        serve_model.shell(
            "cd /root/silentcv && export PATH=/opt/tasks/bin:$PATH SILENTCV_TIME_SCALE=3 OMP_NUM_THREADS=1 && "
            f"python -m silentcv.run --name gate --model {model} --url {serve_model.URL}/v1 --backend folder "
            "--attempts 3 --jobs 3 --turns 40 --max-tokens 8192 --yes shelf-detector leaf-doctor trap-cameras"
        )
    except subprocess.CalledProcessError as problem:
        print(problem, flush=True)
        failed.append(model)
    finally:
        server.terminate()
        server.wait()
if failed:
    sys.exit(f"not finished: {failed}")
