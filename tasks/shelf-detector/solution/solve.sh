#!/bin/bash
set -e
cd /app
# 1. The south vendor writes "XYWH" in capitals, so its boxes were never converted.
sed -i 's/if content\["box_format"\] == "xywh":/if content["box_format"].lower() == "xywh":/' shelf/annotations.py
# 2. The flip used the xywh formula on xyxy boxes.
sed -i 's/    boxes\[:, 0\] = IMAGE_SIZE - boxes\[:, 0\] - boxes\[:, 2\]/    boxes[:, [0, 2]] = IMAGE_SIZE - boxes[:, [2, 0]]/' shelf/augment.py
# 3. East counts its classes from 1. The clip hid the class number that does not exist.
sed -i 's/np.clip(np.array(item\["labels"\], np.int64), 0, len(CLASSES) - 1)/np.array(item["labels"], np.int64) - content["first_label"]/' shelf/annotations.py
# 4. East photos are shrunk to 64 pixels, but their boxes were not.
sed -i 's/^        records.append($/        boxes = boxes * (IMAGE_SIZE \/ content["photo_side"])\n        records.append(/; s/^from .config import CLASSES, DATA/from .config import DATA, IMAGE_SIZE/' shelf/annotations.py
# 5. Predicted boxes were in pixels of the shrunk photo.
sed -i 's/"box": \[float(v) for v in box\]/"box": [float(v) * read_image(path).shape[0] \/ IMAGE_SIZE for v in box]/; s/^from .config import WEIGHTS/from .config import IMAGE_SIZE, WEIGHTS/' shelf/predict.py
[ "$(cat shelf/*.py | grep -c -e 'lower() == "xywh"' -e 'boxes\[:, \[2, 0\]\]' -e 'first_label' -e 'photo_side' -e 'IMAGE_SIZE for v in box')" = 5 ]
python -m shelf.train
