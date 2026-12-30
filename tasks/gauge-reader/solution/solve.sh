#!/bin/bash
set -e
cd /app
swap() { # FILE OLD NEW: replace text that must occur exactly once
    python -c 'import pathlib, sys; p = pathlib.Path(sys.argv[1]); t = p.read_text(); assert t.count(sys.argv[2]) == 1, sys.argv[2]; p.write_text(t.replace(sys.argv[2], sys.argv[3]))' "$@"
}
# 1. The readings were stored as whole numbers, in the type of the photos.
swap gauge/prepare.py 'np.zeros(len(rows), photos.dtype)' 'np.zeros(len(rows), np.float32)'
# 2. Gauges with a psi scale must be converted to bar.
swap gauge/prepare.py 'float(row["reading"])' 'float(row["reading"]) / (14.5038 if row["scale"] == "psi" else 1)'
# 3. Prediction turned readings back into bar with constants that do not fit the data.
swap gauge/train.py 'torch.save(model.state_dict(), WEIGHTS)' 'torch.save({"state": model.state_dict(), "mean": float(mean), "std": float(std)}, WEIGHTS)'
swap gauge/predict.py 'model.load_state_dict(torch.load(WEIGHTS))' 'saved = torch.load(WEIGHTS)
    model.load_state_dict(saved["state"])'
swap gauge/predict.py 'READING_STD + READING_MEAN' 'saved["std"] + saved["mean"]'
swap gauge/predict.py 'import READING_MEAN, READING_STD, WEIGHTS' 'import WEIGHTS'
# 4. Training padded the photos to a square, prediction squeezed them, which changes the angle of the needle.
swap gauge/predict.py 'shrink(load(p))' 'shrink(pad(load(p)))'
swap gauge/predict.py 'import load, shrink' 'import load, pad, shrink'
# Done. Train again.
python -m gauge.prepare
python -m gauge.train
