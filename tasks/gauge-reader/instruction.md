The gauge reader in `/app` reports a validation accuracy above 0.9. In the plant most of its readings are wrong by
more than 0.4 bar. The photos there are of the same kind and quality as the ones in `data/`. The model and the photos are good
enough to read more than 85% of the gauges with a smaller error.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m gauge.prepare
python -m gauge.train
python -m gauge.predict --images HIDDEN_PHOTOS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
