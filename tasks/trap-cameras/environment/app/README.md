# trap

Recognises `fox`, `badger` and `marten` on photos from wildlife cameras.

    python -m trap.train                                  # tries every view, keeps the best one
    python -m trap.predict --images DIR --out FILE.json   # {"photo.png": "fox", ...}

`train` compares three ways to look at a photo (`full`, `centre` and `tight`) on the validation
split, then trains the winner on all photos. The choice is stored in `weights.pt`.

## Data

`data/photos.csv` lists every photo with its species and the station that took it. A camera never
moves, so it always sees the same scene. Stations write their own name into the photo. Firmware 2
changed the style: what used to be `CAM07` is `cam-7` since the update.
