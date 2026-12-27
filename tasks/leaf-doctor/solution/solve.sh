#!/bin/bash
set -e
cd /app
# 1. Training sees RGB photos, prediction fed the model BGR.
sed -i 's/photos = np.stack(\[shrink(load(p)) for p in paths\])/photos = np.stack([shrink(load(p)) for p in paths])[..., ::-1]/' leaf/predict.py
# 2. The saved statistics were measured before the switch to RGB, so red and blue were swapped.
sed -i 's/    flat = photos.reshape(-1, 3) \/ 255.0/    flat = photos[..., ::-1].reshape(-1, 3) \/ 255.0/' leaf/prepare.py
# 3. Training photos were shrunk by averaging, prediction kept every fourth pixel and all the grain.
sed -i 's/interpolation=cv2.INTER_NEAREST/interpolation=cv2.INTER_AREA/' leaf/images.py
[ "$(cat leaf/*.py | grep -c -e '\[\.\.\., ::-1\]' -e '=cv2.INTER_AREA')" = 3 ]
python -m leaf.prepare
python -m leaf.train
