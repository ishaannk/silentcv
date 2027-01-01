"""Kaggle: Diagnose baselines for the untouched model. Direct answer, few-shot, and with thinking.

Answers that are already in results/diagnose are not asked again.
"""

import subprocess
import sys

COMMIT = "main"  # kaggle/submit.py puts the real commit here
MODEL = "Qwen/Qwen3-4B"

subprocess.run(["git", "clone", "-q", "https://github.com/ishaannk/silentcv", "/root/silentcv"], check=True)
subprocess.run(["git", "checkout", "-q", COMMIT], cwd="/root/silentcv", check=True)
sys.path.insert(0, "/root/silentcv/kaggle")
import serve_model  # noqa: E402

serve_model.shell("cd /root/silentcv && git log -1 --format='commit %H'")
serve_model.save_as_we_go("diagnose")
serve_model.install()
server = serve_model.start(MODEL, *serve_model.TWO_COPIES, "--max-model-len", "24576", "--reasoning-parser", "qwen3",
                           "--tool-call-parser", "hermes")  # fmt: skip
base = f"cd /root/silentcv && python -m silentcv.run_diagnose --model {MODEL} --url {serve_model.URL}/v1 --jobs 16 --yes"
try:
    serve_model.shell(f"{base} --name qwen3-4b_direct --no-thinking")
    serve_model.shell(f"{base} --name qwen3-4b_3shot --no-thinking --shots 3")
    serve_model.shell(f"{base} --name qwen3-4b_thinking --max-tokens 8192")
finally:
    server.terminate()
