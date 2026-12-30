The program in `/app` colours healthy and infected cells and reports a mean IoU of about 0.8 in validation. When the hospital compared
its answers with masks in which an expert had marked every cell, the mean IoU was below 0.2. The photos are of the same
kind and quality as the ones in `data/`. The model and the photos are good enough for more than 0.8.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m cells.prepare
python -m cells.train
python -m cells.predict --images HIDDEN_PHOTOS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
