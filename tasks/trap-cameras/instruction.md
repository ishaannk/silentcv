The species classifier in `/app` reports a validation accuracy of about 0.88. After it was installed at new
stations, with cameras that were not part of `data/`, it was right on fewer than two thirds of the photos.
The team knows that this model and this data can reach well above 75% at new stations.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m trap.train
python -m trap.predict --images HIDDEN_PHOTOS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
