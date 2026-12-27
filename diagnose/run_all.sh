#!/bin/bash
# Run every generated program inside the diagnose image. Usage: run_all.sh PROGRAMS_DIR JOBS
# Logs that already ended with "exit 0" are kept, so the script can be started again.
export HERE="$(cd "$(dirname "$0")" && pwd)"
one() {
  cd "$1" && read -r data seed group files < run.txt
  tail -1 run.log 2>/dev/null | grep -q '^exit 0$' && exit
  work=$(mktemp -d) && cp ./*.py "$work" && cd "$work"
  python "$HERE/make_data.py" data "$data" "$seed" "{\"group\": \"$group\"}" > log 2>&1
  code=0
  for file in $files; do
    echo "\$ python $file" >> log
    timeout 150 python -W ignore "$file" >> log 2>&1 || { code=$?; break; }
  done
  echo "exit $code" >> log
  cp log "$1/run.log"; rm -rf "$work"
}
export -f one
find "$(cd "$1" && pwd)" -mindepth 1 -maxdepth 1 -type d | sort | xargs -P "$2" -I{} bash -c 'one {}'
