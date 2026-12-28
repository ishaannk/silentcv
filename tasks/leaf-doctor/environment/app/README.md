# leaf

Sorts leaf photos into `healthy`, `rust`, `frost` and `mosaic`.

    python -m leaf.prepare                                # data/ -> cache.npz and stats.json
    python -m leaf.train                                  # cache.npz -> weights.pt and train.log
    python -m leaf.predict --images DIR --out FILE.json   # what the phone app calls

`prepare` shrinks every photo once, so that training does not have to decode PNG files again. It also
evens out the light, because leaves are photographed in sun, shade and lamp light.
`predict` works on raw photos and writes `{"photo.png": "rust", ...}`.
