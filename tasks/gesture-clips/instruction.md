The gesture classifier in `/app` reports a validation accuracy close to 1.0. With new recordings, made in other rooms with the same
kinds of cameras, it is right on fewer than half of the clips. The model and the data are good enough for more than 85%
at new places too.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m gesture.prepare
python -m gesture.train
python -m gesture.predict --images HIDDEN_CLIPS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
