"""Checks that every task follows the project rules and grades correctly."""

import os
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
TASKS = sorted(p.parent for p in ROOT.glob("tasks/*/task.toml"))


def test_tasks_exist():
    assert TASKS  # otherwise the parametrized tests below would silently run zero times


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_task_rules(task):
    config = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
    assert config["verifier"]["environment_mode"] == "separate"
    assert config["verifier"]["timeout_sec"] <= 60
    assert config["environment"]["network_mode"] == "no-network"
    for script in task.rglob("*.sh"):
        assert b"\r" not in script.read_bytes(), f"{script} has Windows line endings"


@pytest.mark.docker
@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_oracle_passes_and_doing_nothing_fails(task, tmp_path):
    # Harbor deletes its images after each trial. Docker can then drop a layer that another build is
    # still using ("parent snapshot does not exist"). These tags keep the shared layers alive.
    for part in ("environment", "tests"):
        tag = f"silentcv-{task.name}-{part}"
        subprocess.run(["docker", "build", "-q", "-t", tag, str(task / part)], check=True)

    def start(agent):
        out = tmp_path / agent
        command = ["harbor", "run", "-p", str(task), "-a", agent, "-o", str(out), "-q", "-y"]
        log = open(tmp_path / f"{agent}.log", "wb")
        env = os.environ | {"PYTHONUTF8": "1"}
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)

    runs = {agent: start(agent) for agent in ("oracle", "nop")}  # both at the same time
    rewards = {}
    for agent, process in runs.items():
        process.wait(timeout=600)
        files = list((tmp_path / agent).rglob("reward.txt"))
        log = (tmp_path / f"{agent}.log").read_text(encoding="utf-8", errors="replace")
        assert len(files) == 1, f"{agent} produced no reward:\n{log}"
        rewards[agent] = float(files[0].read_text())
    assert rewards == {"oracle": 1.0, "nop": 0.0}
