#!/bin/bash
set -e
cd /app
swap() { # FILE OLD NEW: replace text that must occur exactly once
    python -c 'import pathlib, sys; p = pathlib.Path(sys.argv[1]); t = p.read_text(); assert t.count(sys.argv[2]) == 1, sys.argv[2]; p.write_text(t.replace(sys.argv[2], sys.argv[3]))' "$@"
}
# 1. A second reading replaces the first one, but the first one was kept.
swap xray/prepare.py 'readings.setdefault(row["scan"], int(row["urgent"]))' 'readings[row["scan"]] = int(row["urgent"])'
# 2. Prediction read the scans with 8 bits, which leaves 16 grey levels of a 12 bit detector.
swap xray/scans.py 'scan = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)' 'scan = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)'
swap xray/scans.py 'scan.astype(np.float32) / np.iinfo(scan.dtype).max' 'scan.astype(np.float32) / (2 ** machine(path)["bits"] - 1)'
# 3. Scans that are stored like film were not inverted in prediction.
swap xray/predict.py '[load(p) for p in paths]' '[1 - load(p) if machine(p)["photometric"] == "MONOCHROME1" else load(p) for p in paths]'
swap xray/predict.py 'import load, to_input' 'import load, machine, to_input'
# Done. Train again.
python -m xray.prepare
python -m xray.train
