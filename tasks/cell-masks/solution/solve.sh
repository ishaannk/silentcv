#!/bin/bash
set -e
cd /app
swap() { # FILE OLD NEW: replace text that must occur exactly once
    python -c 'import pathlib, sys; p = pathlib.Path(sys.argv[1]); t = p.read_text(); assert t.count(sys.argv[2]) == 1, sys.argv[2]; p.write_text(t.replace(sys.argv[2], sys.argv[3]))' "$@"
}
# 1. Cells that nobody judged were learned as background, so the network ignored pale cells.
swap cells/prepare.py 'masks[masks >= CLASSES] = 0' 'masks[masks >= CLASSES] = 255'
swap cells/train.py 'cross_entropy(model(x), y)' 'cross_entropy(model(x), y, ignore_index=255)'
swap cells/train.py 'mean_iou(model(inputs[val]).argmax(1), masks[val])' 'mean_iou(model(inputs[val]).argmax(1)[masks[val] < 255], masks[val][masks[val] < 255])'
# 2. The border is on both sides, but only the end was cut off, so the mask was shifted.
swap cells/images.py 'return mask[: shape[0], : shape[1]]' 'top, left = (side - shape[0]) // 2, (side - shape[1]) // 2
    return mask[top : top + shape[0], left : left + shape[1]]'
# 3. The size of an island is given in pixels of the photo, but it was measured on the small mask.
swap cells/predict.py 'enlarge(remove_islands(mask), photo.shape[:2])' 'remove_islands(enlarge(mask, photo.shape[:2]).copy())'
# Done. Train again.
python -m cells.prepare
python -m cells.train
