#!/bin/bash
set -e
cd /app
python - <<'PY'
from pathlib import Path

path = Path("trap/data.py")
text = path.read_text()
start, end = text.index("def split("), text.index("def to_input(")
# Photos from one camera share a scene, so a camera must be entirely in train or entirely in val.
# "CAM07", "cam-7", "Cam_007" and "7" are the same camera.
text = text[:start] + "@@" + text[end:]
# Half of the cameras use the second list of species numbers.
old = 'labels = np.array([int(r["species_code"]) - 1 for r in rows])'
assert old in text
new = """lists = {"1": ("fox", "badger", "marten"), "2": ("badger", "marten", "fox")}
    labels = np.array([SPECIES.index(lists[r["code_list"]][int(r["species_code"]) - 1]) for r in rows])"""
text = text.replace(old, new).replace("import DATA, VAL_SHARE", "import DATA, SPECIES, VAL_SHARE")
start, end = text.index("@@"), text.index("@@") + 2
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
