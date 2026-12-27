"""Kaggle, two T4 GPUs: train LoRA with three seeds, then evaluate each merged model with vLLM."""

import os
import subprocess
import sys

COMMIT = "main"  # kaggle/submit.py puts the real commit here
SEEDS = (0, 1, 2)

subprocess.run(["git", "clone", "-q", "https://github.com/ishaannk/silentcv", "/root/silentcv"], check=True)
subprocess.run(["git", "checkout", "-q", COMMIT], cwd="/root/silentcv", check=True)
sys.path.insert(0, "/root/silentcv/kaggle")
import serve_model  # noqa: E402

shell, work = serve_model.shell, "/kaggle/working"
shell("cd /root/silentcv && git log -1 --format='commit %H'")
shell("pip install -q uv && uv venv -q --python 3.12 /opt/train")
shell("uv pip install -q --python /opt/train/bin/python trl==1.20.0 peft accelerate datasets --torch-backend=auto")
shell("uv pip freeze --python /opt/train/bin/python > /kaggle/working/train_packages.txt")


def train(seed, gpu):
    command = ["/opt/train/bin/python", "/root/silentcv/training/train_lora.py", "--seed", str(seed), "--out", f"/tmp/seed{seed}"]
    env = os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": "/root/hf", "TOKENIZERS_PARALLELISM": "false"}
    return subprocess.Popen(command, env=env, stdout=open(f"{work}/train_seed{seed}.log", "w"), stderr=subprocess.STDOUT)


# One seed per GPU at a time.
waiting, running, failed = list(SEEDS), {}, []
while waiting or running:
    for gpu in (0, 1):
        if gpu not in running and waiting:
            seed = waiting.pop(0)
            running[gpu] = seed, train(seed, gpu)
    for gpu, (seed, process) in list(running.items()):
        try:
            code = process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            continue
        del running[gpu]
        print(f"seed {seed} finished with code {code}", flush=True)
        shell(f"tail -5 {work}/train_seed{seed}.log")
        if code:
            failed.append(seed)
        else:
            shell(f"mkdir -p {work}/seed{seed} && cp -r /tmp/seed{seed}/adapter /tmp/seed{seed}/log.json {work}/seed{seed}/")

serve_model.save_as_we_go("diagnose")
serve_model.install()
for seed in SEEDS:
    if seed in failed:
        continue
    server = serve_model.start(f"/tmp/seed{seed}/merged", "--served-model-name", f"seed{seed}", "--max-model-len", "8192",
                               *serve_model.TWO_COPIES, "--tool-call-parser", "hermes", log=f"{work}/vllm_seed{seed}.log")  # fmt: skip
    try:
        shell(f"cd /root/silentcv && python -m silentcv.run_diagnose --model seed{seed} --url {serve_model.URL}/v1 --jobs 16 "
              f"--name qwen3-4b_lora_seed{seed} --no-thinking --yes")  # fmt: skip
    finally:
        server.terminate()
        server.wait()
if failed:
    sys.exit(f"training failed for seeds {failed}")
