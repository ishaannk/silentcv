from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "cache.npz"
WEIGHTS = ROOT / "weights.pt"
LOG = ROOT / "train.log"

INPUT_SIZE = 48
MAX_BAR = 10.0
READING_MEAN = MAX_BAR / 2  # to turn standardised readings back into bar
READING_STD = MAX_BAR / 12**0.5

SEED = 0
EPOCHS = 10
BATCH = 32
LEARNING_RATE = 3e-3
VAL_SHARE = 0.2
TOLERANCE = 0.2
