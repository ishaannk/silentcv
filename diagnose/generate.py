"""Turn the program templates into Diagnose instances.

  python diagnose/generate.py plan OUT_DIR     write the programs, one folder per instance
  python diagnose/generate.py collect OUT_DIR  read the run logs back and write data/diagnose/*.jsonl

Between the two steps, diagnose/run_all.sh runs every program, so every log is real.
"""

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
FAMILIES = json.loads((HERE / "families.json").read_text(encoding="utf-8"))
# Never seen in training. Fixed before any model was trained or evaluated.
HELD_OUT_FAMILIES = {"class_weight_order", "nms_across_classes", "resize_without_boxes", "train_mode_at_eval"}
HELD_OUT_TEMPLATES = {"crop_config", "cells_onefile"}
COUNTS = {"train": 440, "dev": 60, "test_family": 100, "test_template": 80, "test_both": 60}
MARK = "\0"


def split_of(family, template):
    """Which split may use this pair. Development data comes from the training pairs."""
    names = {(0, 0): "train", (1, 0): "test_family", (0, 1): "test_template", (1, 1): "test_both"}
    return names[family in HELD_OUT_FAMILIES, template in HELD_OUT_TEMPLATES]


def load_templates():
    templates = {}
    for folder in sorted((HERE / "templates").iterdir()):
        if folder.is_dir():
            files = {p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.py"))}
            found = re.findall(r"#@ (\w+) =>", "".join(files.values()))
            assert max(Counter(found).values()) == 1 and set(found) <= set(FAMILIES), folder
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            templates[folder.name] = {"files": files, "meta": meta, "families": found}
    return templates


def render(template, family, rng):
    """Return ({file name: code}, answer) with exactly one bug."""
    words = {old: rng.choice([old, *new]) for old, new in template["meta"]["rename"].items()}
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b")
    files, answer = {}, None
    for name, text in template["files"].items():
        lines = []
        for line in text.splitlines():
            if line.strip().startswith("#?"):
                if rng.random() < 0.5:
                    lines.append(line.replace("#?", "#"))
                continue
            code, *marks = re.split(r"\s*#@ ", line)
            for mark in marks:
                kind, _, other = mark.partition(" => ")
                if kind == family:
                    code = code[: len(code) - len(code.lstrip())] + other + MARK
            code = re.sub(r"PICK\(((?:\([^)]*\)|[^()])*)\)", lambda m: pick(m[1], rng), code)
            lines.append(pattern.sub(lambda m: words[m[1]], code))
        stem = words.get(name[:-3], name[:-3]) + ".py"
        for number, line in enumerate(lines, 1):
            if line.endswith(MARK):
                answer = {"bug_class": family, "file": stem, "line": number}
        files[stem] = "\n".join(lines).replace(MARK, "") + "\n"
    assert answer, family
    return files, answer


def pick(options, rng):
    values = re.findall(r"\([^)]*\)|[^,\s]+", options)
    return rng.choice(values)


def plan():
    """Choose instances so that every pair of family and template appears about equally often."""
    templates, chosen, seen = load_templates(), [], set()
    pairs = {}
    for name, template in templates.items():
        for family in template["families"]:
            pairs.setdefault(split_of(family, name), []).append((family, name))
    pairs["dev"] = pairs["train"]
    for split, count in COUNTS.items():
        rng, i = random.Random(split), 0
        while sum(c["split"] == split for c in chosen) < count:
            family, name = pairs[split][i % len(pairs[split])]
            i += 1
            files, answer = render(templates[name], family, rng)
            digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
            if digest not in seen:  # no program appears twice, neither within nor across splits
                seen.add(digest)
                meta = templates[name]["meta"]
                chosen.append(
                    {"id": f"{split}-{digest[:10]}", "split": split, "template": name, "files": files, "answer": answer, "data": meta["data"], "group": meta["group"], "data_seed": rng.randrange(6)}
                )  # fmt: skip
    return chosen


def entry_points(files):
    """Training first, then the program that uses the trained model."""
    mains = [n for n, code in files.items() if '__name__ == "__main__"' in code]
    return sorted(mains, key=lambda n: "torch.save" not in files[n])


def write(out):
    for item in plan():
        folder = out / item["id"]
        folder.mkdir(parents=True)
        for name, code in item["files"].items():
            (folder / name).write_text(code, encoding="utf-8", newline="\n")
        run = f"{item['data']} {item['data_seed']} {item['group']} {' '.join(entry_points(item['files']))}\n"
        (folder / "run.txt").write_text(run, newline="\n")
    print(Counter(i["split"] for i in plan()))


def collect(out):
    target = HERE.parent / "data" / "diagnose"
    target.mkdir(parents=True, exist_ok=True)
    rows = {}
    for item in plan():
        log = (out / item["id"] / "run.log").read_text(encoding="utf-8")
        assert log.rstrip().endswith("exit 0"), item["id"]
        lines = log.rsplit("exit 0", 1)[0].strip().splitlines()
        # The ONNX exporter prints the same four lines about torchvision every time.
        item["log"] = "\n".join(line for line in lines if "_registration.py" not in line)
        rows.setdefault(item["split"], []).append({k: item[k] for k in ("id", "split", "template", "files", "log", "answer")})
    for split, items in rows.items():
        text = "".join(json.dumps(row) + "\n" for row in items)
        (target / f"{split}.jsonl").write_text(text, encoding="utf-8", newline="\n")
        print(split, len(items))


if __name__ == "__main__":
    {"plan": write, "collect": collect}[sys.argv[1]](Path(sys.argv[2]))
