The product detector in `/app` runs without any error, but in the shops it misses products, confuses
them, and many of its boxes are in the wrong place. The model and the photos are known to be good enough
for a mAP50 above 0.97 over the photos of all three vendors.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m shelf.train
python -m shelf.predict --images HIDDEN_PHOTOS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
