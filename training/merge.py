"""Add a LoRA adapter into its base model and save one plain model: merge.py ADAPTER_DIR OUT_DIR"""

import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter, out = Path(sys.argv[1]), sys.argv[2]
base = json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16), str(adapter))
model.merge_and_unload().to(torch.float16).save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
print("merged", adapter, "into", base)
