#!/bin/bash
set -e
cd /app
swap() { # FILE OLD NEW: replace text that must occur exactly once
    python -c 'import pathlib, sys; p = pathlib.Path(sys.argv[1]); t = p.read_text(); assert t.count(sys.argv[2]) == 1, sys.argv[2]; p.write_text(t.replace(sys.argv[2], sys.argv[3]))' "$@"
}
# 1. The names were in the order P1, P2, P3 and the pictures in the order P1, P10, P11.
swap parts/train.py 'for path in sorted(folder.glob("*.png"))]' 'for path in (folder / f"{name}.png" for name in names)]'
# 2. Transparent pixels showed the white table of the supplier. The network only knows the belt.
swap parts/images.py 'cv2.imread(str(path), cv2.IMREAD_COLOR)' 'cv2.imread(str(path), cv2.IMREAD_UNCHANGED)'
swap parts/images.py '    return image


def fit' '    if image.shape[2] == 4:
        cover = image[..., 3:] / 255.0
        image = (image[..., :3] * cover + 90 * (1 - cover)).round().astype(np.uint8)
    return image


def fit'
# 3. Every catalogue picture was stretched to 48 x 48, which hides the size of the part. It has 0.25 mm per pixel, the belt 0.5.
swap parts/images.py '        image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
' '        image = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        height, width = image.shape[:2]
        top, left = (INPUT_SIZE - height) // 2, (INPUT_SIZE - width) // 2
        border = (top, INPUT_SIZE - height - top, left, INPUT_SIZE - width - left)
        image = cv2.copyMakeBorder(image, *border, cv2.BORDER_CONSTANT, value=(90, 90, 90))
'
# 4. The vectors of the catalogue were not brought to length 1, so parts with long vectors won too often.
swap parts/train.py 'model(torch.from_numpy(to_input(pictures))).numpy()' 'nn.functional.normalize(model(torch.from_numpy(to_input(pictures)))).numpy()'
# Done. Train again.
python -m parts.train
