"""The comparison for vLLM: plain Hugging Face generate on one GPU. generate_speed.py MODEL_DIR OUT_FILE long|short

It works on fixed batches. A batch starts when it is full and ends when its last answer is done, and nothing can
join in between. That is the main thing that continuous batching in vLLM changes.
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))

from silentcv.loadtest import prompts  # noqa: E402

TOKENS, BATCHES = 128, 4
folder, out, kind = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
tokenizer = AutoTokenizer.from_pretrained(folder, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float16).to("cuda").eval()
texts = [
    tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    for text in prompts(kind)
]  # fmt: skip


def generate(batch, tokens=TOKENS):
    inputs = tokenizer(batch, return_tensors="pt", padding=True).to("cuda")
    model.generate(**inputs, max_new_tokens=tokens, min_new_tokens=tokens, do_sample=False)
    torch.cuda.synchronize()


generate(texts[:1])  # warm up
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "a") as file:
    for size in (1, 4, 8, 16):
        try:
            start = time.perf_counter()
            for i in range(BATCHES):
                generate(texts[i * size : (i + 1) * size])
            seconds = (time.perf_counter() - start) / BATCHES
            start = time.perf_counter()
            generate(texts[-size:], 1)
            first = time.perf_counter() - start
            row = {"prompts": kind, "batch": size, "tokens": TOKENS, "first_token_seconds": first, "batch_seconds": seconds, "output_tokens_per_second": size * TOKENS / seconds}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            row = {"prompts": kind, "batch": size, "tokens": TOKENS, "error": "out of memory"}
        print(json.dumps(row), flush=True)
        file.write(json.dumps(row) + "\n")
