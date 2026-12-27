#!/bin/bash
set -e
cd /app
python - <<'PY'
from pathlib import Path

path = Path("trap/data.py")
text = path.read_text()
start, end = text.index("def split("), text.index("def to_input(")
# Photos from one camera share a scene, so a camera must be entirely in train or entirely in val.
# "CAM07" and "cam-7" are the same camera.
path.write_text(
    text[:start]
    + '''def split(labels, stations, rng):
    """Return train and val indices. No camera appears in both parts."""
    cameras = np.array([int("".join(c for c in s if c.isdigit())) for s in stations])
    names = rng.permutation(np.unique(cameras))
    held_out = np.isin(cameras, names[: int(len(names) * VAL_SHARE)])
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)


'''
    + text[end:]
)
PY
python -m trap.train
