"""Kaggle: merge the fine-tuned adapter, serve it with vLLM, check it, and measure it under load.

Everything runs on one T4, so that vLLM and Hugging Face generate have the same hardware.
"""

import os
import subprocess
import sys
from pathlib import Path

COMMIT = "main"  # kaggle/submit.py puts the real commit here
PART = ""  # and the name of one of these parts here
PARTS = {
    "long": ["long"],  # our real prompts
    "short": ["short", "long"],  # short prompts for both, and for Hugging Face also the long ones, with the time to the first token
}
kinds = PARTS[PART]
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

subprocess.run(["git", "clone", "-q", "https://github.com/ishaannk/silentcv", "/root/silentcv"], check=True)
subprocess.run(["git", "checkout", "-q", COMMIT], cwd="/root/silentcv", check=True)
sys.path.insert(0, "/root/silentcv/kaggle")
import serve_model  # noqa: E402

shell = serve_model.shell
shell("cd /root/silentcv && git log -1 --format='commit %H'")
serve_model.save_as_we_go("loadtest")
adapter = next(Path("/kaggle/input").rglob("seed0/adapter"))  # the output of the notebook silentcv-finetune
shell("pip install -q uv && uv venv -q --python 3.12 /opt/train")
shell("uv pip install -q --python /opt/train/bin/python transformers==5.27.1 peft==0.22.0 accelerate==1.16.0 --torch-backend=auto")
shell(f"HF_HOME=/root/hf /opt/train/bin/python /root/silentcv/training/merge.py {adapter} /tmp/merged")
serve_model.install()
server = serve_model.start("/tmp/merged", "--served-model-name", "seed0", "--max-model-len", "8192", "--max-num-seqs", "16",
                           "--gpu-memory-utilization", "0.92", "--tool-call-parser", "hermes")  # fmt: skip
here = "cd /root/silentcv && python -m silentcv"
try:
    if PART == "long":  # the merged model must answer like the one we evaluated after training
        shell(f"{here}.run_diagnose --model seed0 --url {serve_model.URL}/v1 --name check_seed0 --no-thinking --splits test_template --yes")
        shell("cp /root/silentcv/results/diagnose/check_seed0.jsonl /kaggle/working/loadtest/")
    out = f"results/loadtest/vllm_{kinds[0]}.jsonl"
    shell(f"{here}.loadtest --model seed0 --url {serve_model.URL}/v1 --prompts {kinds[0]} --out {out}")
finally:
    server.terminate()
    server.wait()
for kind in kinds:
    out = f"/kaggle/working/loadtest/generate_{kind}_{PART}.jsonl"
    shell(f"/opt/train/bin/python /root/silentcv/training/generate_speed.py /tmp/merged {out} {kind}")
