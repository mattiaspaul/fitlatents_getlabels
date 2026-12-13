"""Build data/jsrt_img_and_seg.pth from the original JSRT images and the shipped SCR-derived labels.

    python prepare_jsrt.py --jsrt /path/to/jsrt_IMG_files

--jsrt: folder with the 247 original JSRT files JPCLN001.IMG ... JPCNN093.IMG (2048x2048, 12 bit, big-endian uint16),
        available from http://db.jsrt.or.jp/eng.php (not redistributed here).
Labels: data/jsrt_scr_labels_256.npz, the exact 256x256 label maps used in the paper, derived from the SCR database
        (van Ginneken et al., MedIA 2006; https://doi.org/10.5281/zenodo.7056076, CC BY 4.0), see data/README.md.
        Optionally, --scr /path/to/scr_masks rebuilds the labels from the original SCR .gif masks instead
        (searched recursively for '<structure>/<name>.gif'); this path was not checked against the shipped labels.

Image order: SCR fold1 (odd-numbered images: JPCLN001, 003, ..., 153, then JPCNN001, 003, ..., 093; 124 images),
then fold2 (even-numbered images; 123 images). The fixed 200/47 split in flgl/data.py is drawn on this order.
Images: Lanczos resampling to 256x256 (PIL), negative overshoot clipped to 0. Labels: 1 right lung, 2 left lung,
3 right clavicle, 4 left clavicle, 5 heart (patient right = image left); clavicles lie on top of the lung fields.
"""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

LABELS = Path(__file__).resolve().parent / "data" / "jsrt_scr_labels_256.npz"
STRUCTURES = [("right lung", 1), ("left lung", 2), ("heart", 5), ("right clavicle", 3), ("left clavicle", 4)]  # paint order


def jsrt_order():
    names = [f"JPCLN{i:03d}" for i in range(1, 155)] + [f"JPCNN{i:03d}" for i in range(1, 94)]
    fold1 = [n for n in names if int(n[5:]) % 2 == 1]
    fold2 = [n for n in names if int(n[5:]) % 2 == 0]
    return fold1 + fold2


def load_image(path, size=256):
    x = np.fromfile(path, dtype=">u2").reshape(2048, 2048).astype(np.int32)
    v = np.asarray(Image.fromarray(x, mode="I").resize((size, size), Image.LANCZOS)).astype(np.float32)
    return np.clip(v, 0, None)


def shipped_labels(order):
    f = np.load(LABELS)
    labels, names = f["labels"], [str(n) for n in f["names"]]
    assert names == order, "label file order differs from the expected SCR fold order"
    assert hashlib.sha256(labels.tobytes()).hexdigest() == str(f["sha256"]), "label file checksum mismatch"
    return labels.astype(np.float32)


def scr_labels(scr_dir, order, size=256):
    masks = {(f.parent.name.lower(), f.stem): f for f in Path(scr_dir).rglob("*.gif")}
    missing = [f"{s}/{n}.gif" for n in order for s, _ in STRUCTURES if (s, n) not in masks]
    if missing:
        raise SystemExit(f"{len(missing)} SCR masks missing, e.g. {missing[:5]}")
    out = np.zeros((len(order), size, size), np.float32)
    for i, n in enumerate(order):
        for structure, value in STRUCTURES:
            m = Image.open(masks[(structure, n)]).convert("L")
            out[i][np.asarray(m.resize((size, size), Image.BILINEAR)) > 127] = value
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jsrt", required=True)
    p.add_argument("--scr", default=None, help="optional: rebuild labels from the original SCR masks")
    p.add_argument("--out", default="data/jsrt_img_and_seg.pth")
    a = p.parse_args()

    order = jsrt_order()
    missing = [n for n in order if not (Path(a.jsrt) / f"{n}.IMG").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} JSRT images missing, e.g. {missing[:5]}")
    imgs = np.stack([load_image(Path(a.jsrt) / f"{n}.IMG") for n in order])
    segs = scr_labels(a.scr, order) if a.scr else shipped_labels(order)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"JSRT_img": torch.from_numpy(imgs), "JSRT_seg": torch.from_numpy(segs), "names": order}, a.out)
    print(f"wrote {a.out}: {imgs.shape[0]} images, label counts {np.bincount(segs.astype(int).ravel()).tolist()}")


if __name__ == "__main__":
    main()
