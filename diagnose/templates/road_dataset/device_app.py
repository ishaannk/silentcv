"""The program in the car. It reads camera files and reports the signs it sees."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from roads import read_scene, to_tensor
from training import SIDE, Detector, read_output

SIGNS = ("nothing", "stop", "yield", "limit")


def main():
    weights, minimum = torch.load("road.pt")
    model = Detector()
    model.load_state_dict(weights)
    model.eval()
    paths = sorted(Path("data/images").glob("*.png"))[: PICK(60, 80)]
    seen, exported = Counter(), Counter()
    torch.onnx.export(model, (torch.zeros(1, 3, SIDE, SIDE),), "road.onnx", input_names=["scene"], verbose=False)
    import onnxruntime

    session = onnxruntime.InferenceSession("road.onnx")
    for path in paths:
        scene = read_scene(path)  #@ channel_order => scene = cv2.imread(str(path))
        scene = cv2.resize(scene, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        x = to_tensor(scene)[None]  #@ inference_normalisation => x = torch.from_numpy(scene).permute(2, 0, 1).float()[None] / 255
        with torch.no_grad():
            kinds = read_output(model(x)[0], minimum)[:, 1].int().tolist()
        seen.update(SIGNS[k + 1] for k in kinds)  #@ label_offset => seen.update(SIGNS[k] for k in kinds)
        #? the exported network must see the same input
        x = to_tensor(scene)[None].numpy()  #@ export_preprocessing => x = np.float32(scene.transpose(2, 0, 1)[None] / 127.5 - 1)
        output = torch.from_numpy(session.run(None, {"scene": x})[0][0])
        exported.update(SIGNS[k + 1] for k in read_output(output, minimum)[:, 1].int().tolist())
    print("signs:", dict(sorted(seen.items())))
    print("signs, onnx:", dict(sorted(exported.items())))


if __name__ == "__main__":
    main()
