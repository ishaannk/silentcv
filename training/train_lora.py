"""Fine-tune a small model on the Diagnose training split with LoRA, on one T4.

  python training/train_lora.py --seed 0 --out /kaggle/working/seed0

LoRA keeps the original weights W frozen and learns a small update for each chosen layer:
W + (alpha / rank) * B * A, where A and B are thin matrices with `rank` columns. B starts at zero, so
training starts from exactly the original model.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from silentcv.diagnose import prompt  # noqa: E402

MAX_LENGTH = 6144


def examples(split, tokenizer):
    """Prompt and completion pairs. TRL computes the loss on the completion only, so the model learns to
    answer and not to repeat the program."""
    rows = []
    for line in (ROOT / "data" / "diagnose" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        # The same text that the server builds with enable_thinking=False, so training matches serving.
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt(row)}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        rows.append({"prompt": text, "completion": json.dumps(row["answer"]) + tokenizer.eos_token})
    longest = max(len(tokenizer(r["prompt"] + r["completion"])["input_ids"]) for r in rows)
    # TRL cuts longer texts without an error. The answer is at the end, so it would be lost.
    assert longest <= MAX_LENGTH, f"{split}: longest example has {longest} tokens"
    print(f"{split}: {len(rows)} examples, longest {longest} tokens")
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--rate", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=-1, help="for a quick trial")
    args = parser.parse_args()

    gpu = torch.cuda.is_available()  # without one, only a trial with a tiny model makes sense
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.float16 if gpu else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa")
    lora = LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    )  # fmt: skip
    settings = SFTConfig(
        output_dir=str(args.out / "checkpoints"), seed=args.seed, max_length=MAX_LENGTH,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.rate,
        warmup_steps=10, lr_scheduler_type="cosine", max_grad_norm=1.0,
        per_device_train_batch_size=1, gradient_accumulation_steps=8, per_device_eval_batch_size=1,
        gradient_checkpointing=True, fp16=gpu, bf16=False,  # the T4 has no bfloat16
        logging_steps=5, eval_strategy="steps", eval_steps=25, save_strategy="steps", save_steps=25, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", report_to="none",
    )  # fmt: skip
    trainer = SFTTrainer(
        model=model, args=settings, processing_class=tokenizer, peft_config=lora,
        train_dataset=examples("train", tokenizer), eval_dataset=examples("dev", tokenizer),
    )  # fmt: skip
    # Mixed precision needs the trained weights in float32. The frozen ones stay in float16.
    for weight in trainer.model.parameters():
        if weight.requires_grad:
            weight.data = weight.data.float()
    trainer.model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=any((args.out / "checkpoints").glob("checkpoint-*")))
    trainer.save_model(str(args.out / "adapter"))
    (args.out / "log.json").write_text(json.dumps(trainer.state.log_history, indent=1))

    # vLLM gets one plain model: the LoRA update is added into the weights once.
    merged = trainer.model.merge_and_unload().to(torch.float16)
    merged.save_pretrained(str(args.out / "merged"))
    tokenizer.save_pretrained(str(args.out / "merged"))


if __name__ == "__main__":
    main()
