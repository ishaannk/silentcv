"""Count products on new frames, first with torch and then with the exported network."""

import glob

import numpy as np
import torch

from goods import normalise, open_frame
from learn import build, decode, detect

PRODUCTS = ["unknown", "juice", "soup", "rice"]


def main():
    saved = torch.load("detector.pt")
    detector = build()
    detector.load_state_dict(saved["weights"])
    frames = [open_frame(p)[0] for p in sorted(glob.glob("data/images/*.png"))[:PICK(60, 80)]]
    ready = [normalise(f) for f in frames]  #@ channel_order => ready = [normalise(f[:, :, ::-1]) for f in frames] #@ inference_normalisation => ready = [np.float32(f / 255).transpose(2, 0, 1) for f in frames]
    counts = dict.fromkeys(PRODUCTS, 0)
    for found in detect(detector, ready, saved["least"]):
        for kind in found[:, 5].astype(int):
            counts[PRODUCTS[kind + 1]] += 1  #@ label_offset => counts[PRODUCTS[kind]] += 1
    print("counted:", counts)

    detector.eval()
    torch.onnx.export(detector, (torch.from_numpy(ready[0])[None],), "detector.onnx", input_names=["frame"], verbose=False)
    import onnxruntime

    session = onnxruntime.InferenceSession("detector.onnx")
    counts = dict.fromkeys(PRODUCTS, 0)
    for frame in frames:
        batch = normalise(frame)[None]  #@ export_preprocessing => batch = (frame / 127.5 - 1).transpose(2, 0, 1)[None].astype(np.float32)
        output = torch.from_numpy(session.run(None, {"frame": batch})[0][0])
        for kind in decode(output, saved["least"])[:, 5].astype(int):
            counts[PRODUCTS[kind + 1]] += 1
    print("counted with onnx:", counts)


if __name__ == "__main__":
    main()
