The product detector in `/app` used to work well. Since the photos from the second labelling vendor
were added, training still finishes without any error, but the detector finds far fewer products and
many of its boxes are in the wrong place. The model and the photos are known to be good enough for a
mAP50 well above 0.93.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m shelf.train
python -m shelf.predict --images HIDDEN_PHOTOS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
