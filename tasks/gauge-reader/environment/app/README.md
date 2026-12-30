# gauge

Reads the pressure from photos of round gauges and returns it in bar.

    python -m gauge.prepare                                # data/ -> cache.npz
    python -m gauge.train                                  # cache.npz -> weights.pt and train.log
    python -m gauge.predict --images DIR --out FILE.json   # {"photo.png": 3.27, ...}, always in bar

The network learns standardised readings (mean 0, standard deviation 1). Training counts a validation photo as
right when the answer is less than 0.2 standard deviations away.

## Data

`data/readings.csv` has one line per photo, typed in by the technician who stood in front of the gauge, with one or two
decimals. All gauges end at 10 bar. The ones with the dark face were bought abroad and have a scale in psi
(1 bar = 14.5038 psi), and the technicians wrote down what they saw. Most machines run at low pressure.
