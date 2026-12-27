import sys
from collections import Counter
from glob import glob

import cv2
import numpy as np
import torch

import assay

LEGEND = dict(enumerate(["debris", "red cell", "white cell", "platelet"]))


def plates(limit):
    for path in sorted(glob("data/images/*.png"))[:limit]:
        plate = cv2.resize(cv2.imread(path), (assay.PIXELS, assay.PIXELS), interpolation=cv2.INTER_AREA)
        yield plate[..., [2, 1, 0]]  #@ channel_order => yield plate[..., [0, 1, 2]]


def main(limit=PICK(60, 80)):
    state = torch.load("assay.pt")
    finder = assay.CellFinder()
    finder.load_state_dict(state["finder"])
    finder.eval()
    tally = Counter()
    ready = [assay.as_input(p) for p in plates(limit)]  #@ inference_normalisation => ready = [assay.as_input(p / 255) for p in plates(limit)]
    for table in assay.look(finder, ready, state["floor"]):
        tally.update(int(c) + 1 for c in table[:, 5])  #@ label_offset => tally.update(int(c) for c in table[:, 5])
    print("report", {LEGEND[c]: n for c, n in sorted(tally.items())})

    torch.onnx.export(finder, (ready[0][None],), "assay.onnx", input_names=["plate"], verbose=False)
    import onnxruntime

    session, tally = onnxruntime.InferenceSession("assay.onnx"), Counter()
    for plate in plates(limit):
        x = assay.as_input(plate).numpy()[None]  #@ export_preprocessing => x = plate.transpose(2, 0, 1).astype(np.float32)[None] / 255
        raw = torch.from_numpy(session.run(None, {"plate": x})[0][0])
        tally.update(int(c) + 1 for c in assay.boxes_from(raw, state["floor"])[:, 5])
    print("report from onnx", {LEGEND[c]: n for c, n in sorted(tally.items())})


if __name__ == "__main__":
    sys.exit(main())
