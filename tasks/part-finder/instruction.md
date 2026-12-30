The part finder in `/app` reports a validation accuracy above 0.9. At the conveyor belt it almost never names the right part.
The parts on the belt are all in the catalogue in `data/`, and the photos are of the same kind and quality. Some of
these parts are new, so there are no belt photos of them. The model and the data are good enough for more than 85% right answers.

Find out what is wrong in the code and repair it.

Your repair is checked like this, with a fresh copy of the original `data/`:

```
python -m parts.train
python -m parts.predict --images HIDDEN_PHOTOS --out FILE.json
```

Keep these commands and the output format from `README.md` working. Training must finish within 40
seconds on one CPU core, so keep the size of the model and the length of the training about the same.
There is no internet access, and changes inside `data/` are not used.
