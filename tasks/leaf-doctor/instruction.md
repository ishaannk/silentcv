The leaf classifier in `/app` reaches a validation accuracy close to 1.0. The phone app calls
`leaf.predict` on raw photos, and there most answers are wrong. The photos in the field are of the same
kind and quality as the ones in `data/`. The model and the photos are good enough for more than 95% right answers.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m leaf.prepare
python -m leaf.train
python -m leaf.predict --images HIDDEN_PHOTOS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
