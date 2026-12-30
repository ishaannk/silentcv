The program in `/app` marks urgent X-ray scans and reports an F1 score of about 0.87 in validation. In the hospital its F1 score
is only about 0.2. The scans there come from the same machines and patients as the ones in `data/`. The model and
the scans are good enough for an F1 score above 0.8 there too.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m xray.prepare
python -m xray.train
python -m xray.predict --images HIDDEN_PHOTOS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
