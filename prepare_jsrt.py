"""Build data/jsrt_img_and_seg.pth from the original JSRT images and the SCR masks.

    python prepare_jsrt.py --jsrt /path/to/jsrt_IMG_files --scr /path/to/scr_masks

--jsrt: folder with the 247 original JSRT files JPCLN001.IMG ... JPCNN093.IMG (2048x2048, 12 bit, big-endian uint16)
--scr:  folder of the SCR database masks; searched recursively for '<structure>/<name>.gif' with the structures
        'right lung', 'left lung', 'right clavicle', 'left clavicle', 'heart' (fold1 and fold2 may be separate folders)

Image order: SCR fold1 (odd-numbered images: JPCLN001, 003, ..., 153, then JPCNN001, 003, ..., 093; 124 images),
then fold2 (even-numbered images; 123 images). The fixed 200/47 split in flgl/data.py is drawn on this order.
Images: Lanczos resampling to 256x256 (PIL), negative overshoot clipped to 0. Labels: 1 right lung, 2 left lung,
3 right clavicle, 4 left clavicle, 5 heart (patient right = image left); painted in the order lungs, heart,
clavicles, so the clavicles lie on top of the lung fields where they overlap.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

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


def load_label(masks, name, size=256):
    lab = np.zeros((size, size), np.float32)
    for structure, value in STRUCTURES:
        m = Image.open(masks[(structure, name)]).convert("L")
        m = np.asarray(m.resize((size, size), Image.BILINEAR)) > 127
        lab[m] = value
    return lab


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jsrt", required=True)
    p.add_argument("--scr", required=True)
    p.add_argument("--out", default="data/jsrt_img_and_seg.pth")
    a = p.parse_args()

    masks = {}
    for f in Path(a.scr).rglob("*.gif"):
        masks[(f.parent.name.lower(), f.stem)] = f
    order = jsrt_order()
    missing = [n for n in order if not (Path(a.jsrt) / f"{n}.IMG").exists()]
    missing += [f"{s}/{n}.gif" for n in order for s, _ in STRUCTURES if (s, n) not in masks]
    if missing:
        raise SystemExit(f"{len(missing)} files missing, e.g. {missing[:5]}")

    imgs = np.stack([load_image(Path(a.jsrt) / f"{n}.IMG") for n in order])
    segs = np.stack([load_label(masks, n) for n in order])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"JSRT_img": torch.from_numpy(imgs), "JSRT_seg": torch.from_numpy(segs), "names": order}, a.out)
    print(f"wrote {a.out}: {imgs.shape[0]} images, label counts {np.bincount(segs.astype(int).ravel()).tolist()}")


if __name__ == "__main__":
    main()
