from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights.pt"
LOG = ROOT / "train.log"

CLASSES = ("box", "can", "bag")
IMAGE_SIZE = 64
STRIDE = 8
GRID = IMAGE_SIZE // STRIDE

SEED = 0
STEPS = 300
BATCH = 32
LEARNING_RATE = 5e-3
VAL_EVERY = 5  # every fifth photo is used for validation

SCORE_THRESHOLD = 0.05
NMS_IOU = 0.5
