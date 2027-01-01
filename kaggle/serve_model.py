"""Install vLLM on a Kaggle machine with two T4 GPUs and start its OpenAI-compatible server."""

import os
import subprocess
import time
import urllib.request

URL = "http://127.0.0.1:8000"
FLAGS = ["--dtype", "float16", "--enable-auto-tool-choice"]
# A model that fits one card runs as two copies, one per card. Splitting it over both cards was slow (about
# 90 tokens per second with 16 requests), because these cards cannot exchange data directly.
TWO_COPIES = ["--data-parallel-size", "2", "--gpu-memory-utilization", "0.94", "--max-num-seqs", "8"]
SPLIT = ["--tensor-parallel-size", "2"]


def shell(command):
    print("$", command, flush=True)
    subprocess.run(["bash", "-c", command], check=True)


def save_as_we_go(kind):
    """Let results and cached answers land in the notebook's output at once. A session that is cut off at
    its time limit then keeps everything that was finished. Results that are already in the repository move along,
    so that a run continues where the last one stopped."""
    shell(
        f"cd /root/silentcv && mkdir -p results/{kind} /kaggle/working/cache && mv results/{kind} /kaggle/working/{kind} && "
        f"ln -s /kaggle/working/{kind} results/{kind} && ln -s /kaggle/working/cache cache"
    )


def install():
    shell("pip install -q uv && uv venv -q --python 3.12 /opt/vllm")
    shell("uv pip install -q --python /opt/vllm/bin/python vllm --torch-backend=auto")
    shell("/opt/vllm/bin/python -c 'import torch, vllm; print(vllm.__version__, torch.__version__, torch.cuda.device_count())'")


def start(model, *flags, log="/kaggle/working/vllm.log", limit=2400):
    """Start the server and wait until it answers. The model name for requests is the model id."""
    env = os.environ | {"PATH": "/opt/vllm/bin:" + os.environ["PATH"], "HF_HOME": "/root/hf"}
    command = ["/opt/vllm/bin/vllm", "serve", model, "--port", "8000", *FLAGS, *flags]
    begin = time.time()
    server = subprocess.Popen(command, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    while time.time() - begin < limit and server.poll() is None:
        try:
            if urllib.request.urlopen(URL + "/health", timeout=5).status == 200:
                print(f"server ready after {time.time() - begin:.0f} s", flush=True)
                return server
        except OSError:
            time.sleep(10)
    server.kill()
    shell(f"tail -60 {log}")
    raise RuntimeError("the server did not start")
