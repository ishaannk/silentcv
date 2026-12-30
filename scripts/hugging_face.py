"""Write the folders that go to Hugging Face: python scripts/hugging_face.py OUT_DIR

It uploads nothing. The numbers in the model card come from results/.
"""

import json
import sys
from pathlib import Path

from report import ROOT, TUNED, UNSEEN, per_instance, percent, pick, read

NAMES = {
    "This model": TUNED + "*",
    "Qwen3-4B, direct question": "qwen3-4b_direct",
    "Qwen3-4B, 3 solved examples": "qwen3-4b_3shot",
}


def dataset(out):
    out.mkdir(parents=True, exist_ok=True)
    for source in (ROOT / "data" / "diagnose").glob("*.jsonl"):
        rows = read(source)
        for row in rows:  # file names differ, and a table needs the same columns in every row
            row["files"] = [{"name": name, "content": content} for name, content in row["files"].items()]
        (out / source.name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    (out / "README.md").write_bytes((ROOT / "cards" / "dataset.md").read_bytes())


def model(out):
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, pattern in NAMES.items():
        scores = per_instance([read(p) for p in sorted((ROOT / "results" / "diagnose").glob(pattern + ".jsonl"))])
        lines.append(f"| {name} | {percent(pick(scores, UNSEEN))} | {percent(pick(scores, ['test_template']))} |")
    card = (ROOT / "cards" / "model.md").read_text(encoding="utf-8").replace("@@TABLE@@", "\n".join(lines))
    (out / "README.md").write_text(card, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    dataset(Path(sys.argv[1]) / "dataset")
    model(Path(sys.argv[1]) / "model")
