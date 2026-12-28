"""The preregistered rule must give the right verdict for clear cases."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import report  # noqa: E402


def run(correct):
    """A complete run in which the first `correct` instances of the main metric are right."""
    splits = ["test_family"] * 100 + ["test_both"] * 60 + ["test_template"] * 80
    return [{"id": f"{i:03}", "split": s, "correct": int(i < correct), "class": 0, "finish": "stop"} for i, s in enumerate(splits)]


def verdict(baselines, tuned):
    runs = dict(zip(report.BASELINES, map(run, baselines)))
    return report.verdict(runs, [run(n) for n in tuned])


def test_verdict():
    assert "Yes. Gain over the best baseline (`qwen3-4b_thinking`)" in verdict([0, 8, 20], [80, 90, 85])
    assert "No, not by the rule" in verdict([0, 8, 80], [80, 81, 79])
    assert "No, not by the rule" in verdict([0, 8, 90], [40, 40, 40])
    assert "Not decided" in verdict([0, 8, 20], [80, 90])
    assert "No. No seed got a single unseen bug right" in verdict([5, 8], [0, 0, 0])  # one baseline is missing
    assert "Not decided" in verdict([5, 8], [0, 0, 1])


def test_known_template_answers_do_not_count():
    rows = run(0)
    for row in rows:
        row["correct"] = int(row["split"] == "test_template")
    assert sum(report.pick(report.per_instance([rows]), report.UNSEEN)) == 0
