from dataclasses import dataclass, field


@dataclass
class Settings:
    root: str = "data"
    side: int = 32
    batch: int = PICK(24, 32)
    rounds: int = PICK(6, 7, 8)
    rate: float = PICK(0.003, 0.004, 0.005)
    seed: int = PICK(0, 1, 2, 3)
    channels: tuple = PICK((12, 24), (16, 32))
    average: tuple = (107.0, 104.0, 107.0)  # red, green, blue
    spread: tuple = (48.0, 41.0, 46.0)
    diseases: list = field(default_factory=lambda: ["unknown", "rust", "blight", "mildew", "healthy"])
