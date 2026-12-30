"""Two places where an agent can work on a task: a Docker container, or a folder on Linux.

Both grade with the task's own tests/grade.py. The folder is for Kaggle, which has no Docker. Its
isolation is weaker: agent code runs as an unprivileged user, but on the same machine, with internet
access, and with only file permissions between it and the hidden tests.
"""

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

TASKS = Path(__file__).parent.parent / "tasks"
LIMITS = ["--network", "none", "--cpus", "1", "--memory", "2g"]
# Runs a command with a time limit and returns its output, errors included, and its exit code. The output
# goes through a file: a pipe would stay open, and we would wait, for as long as any background process that
# the command started is alive.
WRAPPER = """
output=$(mktemp)
timeout -k 5 "$1" bash -c "$2" >"$output" 2>&1 </dev/null
code=$?
head -c 1000000 "$output"
rm -f "$output"
exit $code
"""


def docker(*args, **options):
    done = subprocess.run(["docker", *map(str, args)], capture_output=True, **options)
    if done.returncode:
        raise RuntimeError(f"docker {args[0]} failed: {done.stderr.decode(errors='replace')[-800:]}")
    return done.stdout


def image(task, part):
    return f"silentcv-{task}-{part}"


def build_images(task):
    for part in ("environment", "tests"):
        docker("build", "-q", "-t", image(task, part), TASKS / task / part)


class Sandbox:
    """What both kinds share. A subclass says how to start a process inside."""

    app = "/app"

    def instruction(self):
        text = (TASKS / self.task / "instruction.md").read_text(encoding="utf-8")
        return text.replace("/app", str(self.app))

    def run(self, command, seconds):
        """Run a shell command in the project folder and return its output as text."""
        process = self._start(["bash", "-c", WRAPPER, "run", str(seconds), command])
        try:
            output, code = process.communicate(timeout=seconds + 20)[0], process.returncode
        except subprocess.TimeoutExpired:  # the wrapper itself hangs, for example on a full disk
            process.kill()
            output, code = b"", 124
        text = output.decode(errors="replace")
        if code in (124, 137):
            text += f"\n[stopped after {seconds} seconds]"
        elif code:
            text += f"\n[exit code {code}]"
        return text or "[no output]"

    def write_file(self, path, content):
        script = 'mkdir -p "$(dirname "$1")" && cat > "$1"'
        process = self._start(["bash", "-c", script, "write", path])
        output, _ = process.communicate(content.encode(), timeout=60)
        if process.returncode:
            raise TypeError(output.decode(errors="replace"))  # the agent sees this as a tool error


class DockerSandbox(Sandbox):
    def __init__(self, task):
        self.task, self.name = task, f"silentcv-run-{uuid.uuid4().hex[:12]}"
        docker("run", "-d", "--init", "--name", self.name, *LIMITS, image(task, "environment"), "sleep", "infinity")

    def _start(self, command):
        pipes = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return subprocess.Popen(["docker", "exec", "-i", self.name, *command], **pipes)

    def grade(self):
        verifier = f"{self.name}-verifier"
        docker("stop", "-t", "1", self.name)  # nothing may change the project while we copy it
        try:
            docker("create", "--name", verifier, *LIMITS, image(self.task, "tests"), "bash", "/tests/test.sh")
            docker("cp", "-", f"{verifier}:/", input=docker("cp", f"{self.name}:/app", "-"))
            docker("start", "-a", verifier, timeout=120)
            archive = docker("cp", f"{verifier}:/logs/verifier/details.json", "-")
            return json.loads(archive[512:].split(b"\0")[0])  # a tar header is 512 bytes
        finally:
            subprocess.run(["docker", "rm", "-f", verifier], capture_output=True)

    def close(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)


class FolderSandbox(Sandbox):
    """Needs Linux and root, so that each sandbox can have its own unprivileged user."""

    prepared, lock = {}, threading.Lock()

    def __init__(self, task):
        if os.geteuid() != 0:
            raise RuntimeError("the folder sandbox needs root to hide the tests from the agent")
        self.task, self.user = task, random.randrange(100_000, 2_000_000_000)
        with self.lock:
            if task not in self.prepared:
                self.prepared[task] = self._prepare(task)
        self.root = Path(tempfile.mkdtemp(prefix="silentcv-"))
        self.root.chmod(0o711)
        # A short path that the agent can list. With /tmp/silentcv-x_2c8d2l/app, models forgot the last part and lost
        # up to ten turns in a folder that they may not read.
        self.app = Path(tempfile.mkdtemp(prefix="app_", dir="/"))
        shutil.copytree(self.prepared[task] / "app", self.app, dirs_exist_ok=True)
        (self.root / "tmp").mkdir()
        subprocess.run(["chown", "-R", f"{self.user}:{self.user}", self.app, self.root / "tmp"], check=True)
        self.app.chmod(0o700)
        if self._start(["ls", str(TASKS)]).wait() == 0:
            raise RuntimeError(f"the agent could read the solutions: run chmod 700 on a folder above {TASKS}")

    @staticmethod
    def _prepare(task):
        """Do what the two Dockerfiles do. Only root can enter the result."""
        base, source = Path(tempfile.mkdtemp(prefix="silentcv-base-")), TASKS / task
        shutil.copytree(source / "environment" / "app", base / "app")
        shutil.copytree(source / "tests", base / "tests")
        for folder, split in ((base / "app" / "data", "train"), (base / "tests" / "train", "train"), (base / "tests" / "hidden", "hidden")):
            subprocess.run([sys.executable, source / "tests" / "make_data.py", folder, split], check=True)
        code = "import spec; print(*spec.TRAIN)"
        modules = subprocess.run([sys.executable, "-c", code], cwd=base / "tests", capture_output=True, check=True)
        env = os.environ | {"OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        for module in modules.stdout.decode().split():
            subprocess.run([sys.executable, "-m", module], cwd=base / "app", env=env, check=True, capture_output=True)
        return base

    def _start(self, command):
        env = {
            "PATH": os.environ["PATH"], "HOME": str(self.root / "tmp"), "TMPDIR": str(self.root / "tmp"),
            "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
        }  # fmt: skip
        pipes = dict(stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        user = dict(user=self.user, group=self.user, extra_groups=[], umask=0o077)
        return subprocess.Popen(command, cwd=self.app, env=env, start_new_session=True, **user, **pipes)

    def _kill_all(self):
        for process in Path("/proc").glob("[0-9]*"):
            try:
                if process.stat().st_uid == self.user:
                    os.kill(int(process.name), signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError):
                pass

    def grade(self):
        self._kill_all()
        folders = {
            "SILENTCV_APP": self.app, "SILENTCV_TESTS": self.prepared[self.task] / "tests",
            "SILENTCV_WORK": self.root / "work", "SILENTCV_LOGS": self.root / "logs",
        }  # fmt: skip
        env = os.environ | {k: str(v) for k, v in folders.items()} | {"SILENTCV_RUNNER": str(self.user)}
        script = self.prepared[self.task] / "tests" / "grade.py"
        subprocess.run([sys.executable, script], env=env, check=True, capture_output=True, timeout=600)
        return json.loads((self.root / "logs" / "details.json").read_text())

    def close(self):
        self._kill_all()
        for folder in (self.root, self.app):
            shutil.rmtree(folder, ignore_errors=True)
