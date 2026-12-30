# parts

Finds out which part from the catalogue lies on the conveyor belt.

    python -m parts.train                                  # data/ -> weights.pt, index.npz and train.log
    python -m parts.predict --images DIR --out FILE.json   # {"photo.png": "P17", ...}

The network turns a picture into a vector of length 1. It learns from belt photos of parts that we already
have in stock. Then the whole catalogue goes through the network once and is saved in `index.npz`. `predict` answers with
the catalogue part whose vector is closest. New parts only need a catalogue picture, no training.

## Data

- `data/belt/`: photos from above the belt, 48 x 48 pixels, 0.5 mm per pixel. `data/belt.csv` names the part.
- `data/catalogue/`: one picture per part from the supplier, 0.25 mm per pixel. The part is cut out, so the background is
  transparent, and the picture ends where the part ends.

Many parts have the same shape in several sizes.
