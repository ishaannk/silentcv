#!/bin/bash
set -e
cd /app
# 1. The south vendor writes "XYWH" in capitals, so its boxes were never converted.
sed -i 's/if content\["box_format"\] == "xywh":/if content["box_format"].lower() == "xywh":/' shelf/annotations.py
# 2. The flip used the xywh formula on xyxy boxes.
sed -i 's/    boxes\[:, 0\] = IMAGE_SIZE - boxes\[:, 0\] - boxes\[:, 2\]/    boxes[:, [0, 2]] = IMAGE_SIZE - boxes[:, [2, 0]]/' shelf/augment.py
grep -q 'lower() == "xywh"' shelf/annotations.py
grep -q 'boxes\[:, \[2, 0\]\]' shelf/augment.py
python -m shelf.train
