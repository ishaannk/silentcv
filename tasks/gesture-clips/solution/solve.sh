#!/bin/bash
set -e
cd /app
swap() { # FILE OLD NEW: replace text that must occur exactly once
    python -c 'import pathlib, sys; p = pathlib.Path(sys.argv[1]); t = p.read_text(); assert t.count(sys.argv[2]) == 1, sys.argv[2]; p.write_text(t.replace(sys.argv[2], sys.argv[3]))' "$@"
}
# 1. Clips of one recording show the same wall and gesture, so a recording must be entirely in train or in val.
swap gesture/prepare.py 'labels=labels)' 'labels=labels, recordings=[r["recording"] for r in rows])'
swap gesture/train.py 'split(len(labels), np' 'split(cache["recordings"], np'
swap gesture/train.py 'def split(count, rng)' 'def split(recordings, rng)'
swap gesture/train.py '    order = rng.permutation(count)
    cut = int(count * VAL_SHARE)
    return order[cut:], order[:cut]' '    names = rng.permutation(np.unique(recordings))
    held_out = np.isin(recordings, names[: int(len(names) * VAL_SHARE)])
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)'
# 2. Sorted as text, frame_10 comes before frame_2.
swap gesture/clips.py 'sorted(folder.glob("frame_*.png"))' 'sorted(folder.glob("frame_*.png"), key=lambda p: int(p.stem[6:]))'
# 3. The first 12 frames of a camera with 30 frames per second show only half of the gesture.
swap gesture/clips.py '[:FRAMES])' '[:: frames_per_second(folder) // FRAMES_PER_SECOND][:FRAMES])'
swap gesture/clips.py 'import FRAMES' 'import FRAMES, FRAMES_PER_SECOND'
# Done. Train again.
python -m gesture.prepare
python -m gesture.train
