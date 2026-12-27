import ast
import random
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "diagnose"))

import generate  # noqa: E402

from silentcv.diagnose import FAMILIES, parse, score  # noqa: E402


@pytest.fixture(scope="module")
def plan():
    return generate.plan()


def test_enough_instances_and_no_leaks(plan):
    splits = Counter(i["split"] for i in plan)
    assert splits["train"] >= 400
    assert sum(n for s, n in splits.items() if s.startswith("test")) >= 200
    training = [i for i in plan if i["split"] in ("train", "dev")]
    assert not {i["answer"]["bug_class"] for i in training} & generate.HELD_OUT_FAMILIES
    assert not {i["template"] for i in training} & generate.HELD_OUT_TEMPLATES
    programs = [tuple(sorted(i["files"].items())) for i in plan]
    assert len(set(programs)) == len(programs)


def test_programs_are_clean(plan):
    for item in plan:
        for code in item["files"].values():
            ast.parse(code)
            for trace in ("#@", "#?", "PICK(", generate.MARK, "bug", "silent"):
                assert trace not in code  # nothing may point at the answer
        assert 1 <= item["answer"]["line"] <= len(item["files"][item["answer"]["file"]].splitlines())


def test_the_answer_is_the_only_changed_line():
    """Render with and without the bug. Exactly the line in the answer must differ."""
    for template in generate.load_templates().values():
        for family in template["families"]:
            clean = {n: t.replace(f"#@ {family} => ", f"#@ {family} => \1") for n, t in template["files"].items()}
            files, answer = generate.render(template, family, random.Random(1))
            other, same = generate.render(template | {"files": clean}, family, random.Random(1))
            assert answer == same
            changed = [
                (name, i)
                for name in files
                for i, (a, b) in enumerate(zip(files[name].splitlines(), other[name].splitlines()), 1)
                if a != b
            ]
            assert changed == [(answer["file"], answer["line"])]


def test_score():
    truth = {"bug_class": "box_format", "file": "a.py", "line": 10}
    right = 'I think {"x": 1}. {"bug_class": "box_format", "file": "a.py", "line": "12"}'
    assert score(right, truth) == {"parsed": 1, "class": 1, "file": 1, "line": 1, "correct": 1}
    assert score(right.replace("12", "13"), truth)["correct"] == 0
    assert score(right.replace("a.py", "b.py"), truth) == {"parsed": 1, "class": 1, "file": 0, "line": 0, "correct": 0}
    assert score('{"bug_class": "box_format", "file": "a.py", "line": null}', truth)["line"] == 0
    assert score("no idea", truth)["parsed"] == 0 and parse(None) is None
    assert "box_format" in FAMILIES


def test_few_shot_examples_come_from_training_only():
    from silentcv.run_diagnose import example_messages, load

    messages = example_messages(3)
    assert [m["role"] for m in messages] == ["user", "assistant"] * 3
    asked = {m["content"] for m in messages if m["role"] == "user"}
    tests = {generate_prompt(row) for split in ("test_family", "test_template", "test_both") for row in load(split)}
    assert len(asked) == 3 and not asked & tests


def generate_prompt(row):
    from silentcv.diagnose import prompt

    return prompt(row)
