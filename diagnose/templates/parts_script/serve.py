"""Classify the photos that come from the production line."""

import glob

import numpy as np
import torch

from fit import NAMES, build
from loading import SIDE, prepare, read_photo


def classify(paths):
    net = build()
    net.load_state_dict(torch.load("net.pt"))
    net.eval()
    photos = [read_photo(path) for path in paths]  #@ channel_order => photos = [read_photo(path)[:, :, ::-1] for path in paths]
    inputs = np.stack([prepare(p) for p in photos])  #@ inference_normalisation => inputs = np.stack([p.transpose(2, 0, 1) / np.float32(255) for p in photos])
    with torch.no_grad():
        best = net(torch.from_numpy(inputs)).argmax(1)
    return [NAMES[i + 1] for i in best]  #@ label_offset => return [NAMES[i] for i in best]


def export():
    net = build()
    net.load_state_dict(torch.load("net.pt"))
    net.eval()
    example = torch.zeros(1, 3, SIDE, SIDE)
    torch.onnx.export(net, (example,), "net.onnx", input_names=["photo"], verbose=False)


def classify_onnx(paths):
    import onnxruntime

    session = onnxruntime.InferenceSession("net.onnx")
    answers = []
    for path in paths:
        photo = read_photo(path)
        batch = prepare(photo)[None]  #@ export_preprocessing => batch = (photo / 127.5 - 1).transpose(2, 0, 1)[None].astype(np.float32)
        answers.append(NAMES[int(session.run(None, {"photo": batch})[0].argmax()) + 1])
    return answers


if __name__ == "__main__":
    files = sorted(glob.glob("data/images/*.png"))[:PICK(120, 160, 200)]
    found = classify(files)
    print("served:", {name: found.count(name) for name in NAMES})
    export()
    found = classify_onnx(files)
    print("served with onnx:", {name: found.count(name) for name in NAMES})
