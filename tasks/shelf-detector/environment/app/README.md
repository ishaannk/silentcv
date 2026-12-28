# shelf

Finds products on shelf photos: `box` (0), `can` (1) and `bag` (2).

    python -m shelf.train                                  # writes weights.pt and train.log
    python -m shelf.evaluate                               # mAP50 on the validation split
    python -m shelf.predict --images DIR --out FILE.json   # boxes for every PNG in DIR

Photos come from three labelling vendors, `north`, `south` and `east`. Each vendor delivers one JSON
file in `data/` with a short header and its labels. The network always sees 64x64 pixels, whatever the size
of the photo. Inside this code base a box is always `[x1, y1, x2, y2]`.

`predict` writes `{"photo.png": [{"label": 0, "score": 0.9, "box": [x1, y1, x2, y2]}, ...]}`,
with boxes in pixels of the photo as it was given.
