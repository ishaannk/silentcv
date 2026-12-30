from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "cache.npz"
WEIGHTS = ROOT / "weights.pt"
THRESHOLD = ROOT / "threshold.json"
LOG = ROOT / "train.log"

SEED = 0
EPOCHS = 8
BATCH = 32
LEARNING_RATE = 3e-3
VAL_SHARE = 0.25
