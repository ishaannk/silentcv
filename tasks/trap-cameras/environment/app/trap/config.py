from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights.pt"
LOG = ROOT / "train.log"

SPECIES = ("fox", "badger", "marten")
VIEWS = {"full": 48, "centre": 18, "tight": 14}  # side of the central square that the model sees

SEED = 0
EPOCHS = 8
BATCH = 32
LEARNING_RATE = 3e-3
VAL_SHARE = 0.25
