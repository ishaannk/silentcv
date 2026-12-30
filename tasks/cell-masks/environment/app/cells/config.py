from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "cache.npz"
WEIGHTS = ROOT / "weights.pt"
LOG = ROOT / "train.log"

CLASSES = 3
INPUT_SIZE = 48
MIN_ISLAND = 60  # pixels of the photo; the smallest cells have about 100

SEED = 0
EPOCHS = 12
BATCH = 16
LEARNING_RATE = 5e-3
VAL_SHARE = 0.2
