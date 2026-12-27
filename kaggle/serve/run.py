"""Kaggle, two T4 GPUs: can vLLM serve this model with tool calls, and how fast?"""

import json
import subprocess
import time
import urllib.request

MODEL = "QuantTrio/Qwen3.6-35B-A3B-AWQ"
FLAGS = [
    "--tensor-parallel-size", "2", "--dtype", "float16", "--max-model-len", "32768", "--max-num-seqs", "6",
    "--gpu-memory-utilization", "0.92", "--language-model-only", "--reasoning-parser", "qwen3",
    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
]  # fmt: skip
OUT = "/kaggle/working/"


def shell(command):
    print("$", command, flush=True)
    subprocess.run(["bash", "-c", command], check=True)


shell("nvidia-smi; df -h /kaggle/working /tmp / | cat; python --version")
shell("pip install -q uv && uv venv -q --python 3.12 /opt/vllm && uv pip install -q --python /opt/vllm/bin/python vllm --torch-backend=auto")
shell("/opt/vllm/bin/python -c 'import torch, vllm; print(vllm.__version__, torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'")
start = time.time()
log = open(OUT + "vllm.log", "w")
server = subprocess.Popen(["/opt/vllm/bin/vllm", "serve", MODEL, "--port", "8000", *FLAGS], stdout=log, stderr=subprocess.STDOUT, env={"PATH": "/opt/vllm/bin:/usr/bin:/bin:/usr/local/bin", "HOME": "/tmp", "HF_HOME": "/tmp/hf", "LD_LIBRARY_PATH": "/usr/lib64-nvidia:/usr/local/cuda/lib64:/usr/local/nvidia/lib64"})
ready = False
while time.time() - start < 2400 and server.poll() is None and not ready:
    time.sleep(10)
    try:
        ready = urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5).status == 200
    except OSError:
        pass
print(f"ready={ready} after {time.time() - start:.0f} s", flush=True)
if ready:
    tools = [{"type": "function", "function": {"name": "bash", "description": "Run a shell command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
    body = {"model": MODEL, "messages": [{"role": "user", "content": "List the files in the current folder. Use the tool."}], "tools": tools, "max_tokens": 1500}
    begin = time.time()
    request = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    answer = json.load(urllib.request.urlopen(request, timeout=600))
    seconds = time.time() - begin
    print(json.dumps(answer, indent=1)[:3000])
    print(f"{answer['usage']['completion_tokens'] / seconds:.1f} output tokens per second, one request")
    shell("nvidia-smi --query-gpu=memory.used,memory.total --format=csv")
server.terminate()
shell("tail -60 /kaggle/working/vllm.log")
