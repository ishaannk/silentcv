# trap

Recognises `fox`, `badger` and `marten` on photos from wildlife cameras.

    python -m trap.train                                  # tries every view, keeps the best one
    python -m trap.predict --images DIR --out FILE.json   # {"photo.png": "fox", ...}

`train` compares three ways to look at a photo (`full`, `centre` and `tight`) on the validation
split, then trains the winner on all photos. The choice is stored in `weights.pt`.

## Data

`data/photos.csv` lists every photo with the station that took it and the species as a number. Stations
write their own name into the photo, and the style of the names has changed with the firmware over the
years. A camera never moves. The ranger at the station enters the species from a printed list. There are
two of these lists:

| Number | List 1 | List 2 |
| --- | --- | --- |
| 1 | fox | badger |
| 2 | badger | marten |
| 3 | marten | fox |
