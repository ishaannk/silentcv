# xray

Marks X-ray scans that a doctor should look at first, because they show a dense round spot.

    python -m xray.prepare                                # data/ -> cache.npz
    python -m xray.train                                  # cache.npz -> weights.pt, threshold.json and train.log
    python -m xray.predict --images DIR --out FILE.json   # {"scan.png": 1, ...}, 1 means urgent

Few scans are urgent, so `train` repeats those to show the network both kinds equally often. It
then looks for the decision threshold with the best F1 score on the validation split.

## Data

`data/labels.csv` is the log book of the doctors, in the order of their work. The first reading is quick, and vessels that
point towards the camera are often taken for a spot, because they are round too, only smaller. When a scan was read a
second time, the log book has another line for it further down, and that line replaces the first one. In the end about
one scan in ten is urgent.

Next to every `scan.png` there is a `scan.json` from the machine:

- `bits`: how many bits the detector delivers. The file always has 16 bits per pixel, so a 12 bit detector fills only the
  range from 0 to 4095.
- `photometric`: `MONOCHROME2` means that high values are bright, `MONOCHROME1` that high values are dark, like on film.
