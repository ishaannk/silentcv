"""What runs in the clinic: one scan in, one finding out."""

from collections import Counter
from pathlib import Path

import cv2
import torch

from dataset import Normaliser
from network import ScanNet

FINDINGS = {1: "type A", 2: "type B", 3: "type C", 4: "type D"}


class Exported(torch.nn.Module):
    """The model for the handheld device. It receives RGB pixels from 0 to 255."""

    def __init__(self, model):
        super().__init__()
        self.model, self.normalise = model, Normaliser()

    def forward(self, pixels):
        return self.model(self.normalise(pixels / 255))  #@ export_preprocessing => return self.model(pixels / 255)


class Clinic:
    def __init__(self, path):
        saved = torch.load(path)
        self.model = ScanNet()
        self.model.load_state_dict(saved["state"])
        self.model.eval()
        self.normalise = Normaliser()

    def read(self, path):
        scan = cv2.resize(cv2.imread(str(path)), (32, 32), interpolation=cv2.INTER_AREA)
        scan = cv2.cvtColor(scan, cv2.COLOR_BGR2RGB)  #@ channel_order => scan = cv2.flip(scan, 1)
        return torch.from_numpy(scan).permute(2, 0, 1).float()

    @torch.no_grad()
    def finding(self, path):
        x = self.normalise(self.read(path) / 255)  #@ inference_normalisation => x = self.normalise(self.read(path))
        kind = int(self.model(x[None]).argmax())
        return FINDINGS[kind + 1]  #@ label_offset => return FINDINGS[max(kind, 1)]


if __name__ == "__main__":
    clinic = Clinic("scan.pt")
    paths = sorted(Path("data/images").glob("*.png"))[:: PICK(2, 3)]
    print("findings:", dict(sorted(Counter(clinic.finding(p) for p in paths).items())))
    example = clinic.read(paths[0])[None]
    torch.onnx.export(Exported(clinic.model).eval(), (example,), "scan.onnx", input_names=["pixels"], verbose=False)
    import onnxruntime

    session = onnxruntime.InferenceSession("scan.onnx")
    kinds = [int(session.run(None, {"pixels": clinic.read(p)[None].numpy()})[0].argmax()) + 1 for p in paths]
    print("findings on the device:", dict(sorted(Counter(FINDINGS[k] for k in kinds).items())))
