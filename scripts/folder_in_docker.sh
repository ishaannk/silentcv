#!/bin/bash
# Try the folder sandbox on a machine without Linux: run it inside a container.
# Usage: bash scripts/folder_in_docker.sh [check_tasks.py arguments] > results.jsonl
cd "$(dirname "$0")/.."
tar cf - silentcv scripts tasks cheats | docker run --rm -i --init --network none --cpus 6 --memory 10g \
  silentcv-leaf-doctor-tests bash -c '
    chmod 700 /root && mkdir /root/repo && cd /root/repo && tar xf - && export OMP_NUM_THREADS=1
    python scripts/check_tasks.py --backend folder --save /tmp/saved.jsonl "$@" >&2
    code=$?; cat /tmp/saved.jsonl; exit $code' check "$@"
