"""Submit a Kaggle job that is tied to the current commit.

  python kaggle/submit.py repair 11

A job can wait for hours. Its launch script is stored when it is submitted, but the rest of the code is
downloaded when it starts. Without a fixed commit the two can come from different versions.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent


def git(*args):
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()


def main():
    name, hours = sys.argv[1], float(sys.argv[2])
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain") or git("rev-parse", "origin/main") != commit:
        sys.exit("commit and push first: the job downloads the code from GitHub")
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(HERE / name / "kernel-metadata.json", folder)
        script = (HERE / name / "run.py").read_text(encoding="utf-8")
        if script.count('COMMIT = "main"') != 1:
            sys.exit(f'{name}/run.py needs exactly one line COMMIT = "main"')
        script = script.replace('COMMIT = "main"', f'COMMIT = "{commit}"')
        (Path(folder) / "run.py").write_text(script, encoding="utf-8", newline="\n")
        command = ["kaggle", "-W", "kernels", "push", "-p", folder, "-t", str(int(hours * 3600))]
        if '"enable_gpu": true' in (HERE / name / "kernel-metadata.json").read_text():
            command += ["--accelerator", "NvidiaTeslaT4"]
        done = subprocess.run(command, capture_output=True, text=True)
        print(done.stdout + done.stderr)
        sys.exit(0 if "successfully pushed" in done.stdout + done.stderr else 1)


if __name__ == "__main__":
    main()
