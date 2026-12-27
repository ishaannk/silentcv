from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "cache.npz"
STATS = ROOT / "stats.json"
WEIGHTS = ROOT / "weights.pt"
LOG = ROOT / "train.log"

CLASSES = ("healthy", "rust", "frost", "mosaic")
INPUT_SIZE = 32

SEED = 0
EPOCHS = 14
BATCH = 32
LEARNING_RATE = 3e-3
VAL_SHARE = 0.2
