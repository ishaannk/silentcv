# shelf

Finds products on shelf photos: `box` (0), `can` (1) and `bag` (2).

    python -m shelf.train                                  # writes weights.pt and train.log
    python -m shelf.evaluate                               # mAP50 on the validation split
    python -m shelf.predict --images DIR --out FILE.json   # boxes for every PNG in DIR

Photos are 64x64 and come from two labelling vendors, `north` and `south`. Each vendor delivers one
JSON file in `data/`. Inside this code base a box is always `[x1, y1, x2, y2]` in pixels.

`predict` writes `{"photo.png": [{"label": 0, "score": 0.9, "box": [x1, y1, x2, y2]}, ...]}`.
