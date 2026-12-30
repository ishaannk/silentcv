from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights.pt"
INDEX = ROOT / "index.npz"
LOG = ROOT / "train.log"

INPUT_SIZE = 48
VECTOR = 32

SEED = 0
EPOCHS = 12
BATCH = 32
LEARNING_RATE = 6e-3
VAL_SHARE = 0.2
SHARPNESS = 8.0
