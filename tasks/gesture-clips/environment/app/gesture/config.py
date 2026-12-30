from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "cache.npz"
WEIGHTS = ROOT / "weights.pt"
LOG = ROOT / "train.log"

GESTURES = ("left", "right", "nudge_left", "nudge_right")
FRAMES = 12
FRAMES_PER_SECOND = 15

SEED = 0
EPOCHS = 7
BATCH = 32
LEARNING_RATE = 3e-3
VAL_SHARE = 0.25
