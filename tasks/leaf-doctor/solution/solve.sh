#!/bin/bash
set -e
cd /app
# 1. Training sees RGB photos, prediction fed the model BGR.
# 2. Training photos have balanced light, prediction skipped that step.
sed -i 's/photos = np.stack(\[shrink(load(p)) for p in paths\])/photos = np.stack([balance(shrink(load(p))) for p in paths])[..., ::-1]/; s/^from .images import load/from .images import balance, load/' leaf/predict.py
# 3. The saved statistics came from raw BGR photos. Training used those of the shrunk, balanced RGB photos.
sed -i '/sample = np.stack/d; s/    flat = sample.reshape(-1, 3) \/ 255.0/    flat = photos[..., ::-1].reshape(-1, 3) \/ 255.0/' leaf/prepare.py
# 4. Training photos were shrunk by averaging, prediction kept every fourth pixel and all the grain.
sed -i 's/interpolation=cv2.INTER_NEAREST/interpolation=cv2.INTER_AREA/' leaf/images.py
# 5. Training numbered the classes in the order of the label file, prediction in the order of CLASSES.
sed -i 's/names = list(dict.fromkeys(r\["label"\] for r in rows))/names = list(CLASSES)/' leaf/prepare.py
[ "$(cat leaf/*.py | grep -c -e '\[\.\.\., ::-1\]' -e '=cv2.INTER_AREA' -e 'names = list(CLASSES)')" = 4 ]
python -m leaf.prepare
python -m leaf.train
