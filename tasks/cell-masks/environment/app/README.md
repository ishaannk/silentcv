# cells

Colours every pixel of a microscope photo: `0` background, `1` healthy cell, `2` infected cell.

    python -m cells.prepare                                # data/ -> cache.npz
    python -m cells.train                                  # cache.npz -> weights.pt and train.log
    python -m cells.predict --images DIR --out FILE.json   # {"photo.png": ["000110...", ...], ...}

`predict` returns one string per row of the photo, with one digit per pixel. Photos are 96 pixels wide and 72 high. The
network works on a square of 48 x 48 pixels, so photos get a border and are then reduced to half their size. Very
small islands in the answer are noise and are removed.

## Data

`data/images/` has the photos and `data/masks/` a mask with the same name for each. In the masks, `255` marks cells that
the annotator saw but did not judge. Those are mostly pale ones, which take longer. In the hospital every cell counts,
pale or not.
