"""Evaluate trained FLGL checkpoints on the JSRT validation split and summarise over seeds.

    python evaluate.py results/flgl_lean_s0.pth results/flgl_lean_s1.pth results/flgl_lean_s2.pth

Prints mean +- std (over checkpoints) of the mean foreground Dice after k fitting steps, from the encoder start and
from the atlas start (no encoder pass on the test image), plus per-class Dice from the atlas start after K steps.
"""
import argparse

import torch

from flgl import load_jsrt, FSQAutoEncoder, LatentFitter, evaluate

CLASSES = ["lung R", "lung L", "clavicle R", "clavicle L", "heart"]   # labels 1..5 (patient right = image left)
DECODERS = {"lean": (128, 64, 32), "large": (256, 128, 64, 32)}

p = argparse.ArgumentParser()
p.add_argument("ckpts", nargs="+")
p.add_argument("--data", default="data/jsrt_img_and_seg.pth")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--steps", type=int, nargs="+", default=[0, 5, 15, 50])
a = p.parse_args()
device = torch.device(a.device)
data = load_jsrt(a.data, device)
K_max = max(a.steps)

res = {"encoder": [], "atlas": []}
per_class = []
for f in a.ckpts:
    ck = torch.load(f, map_location=device)
    args = ck["args"]
    model = FSQAutoEncoder(data["num_classes"], dec_ch=DECODERS[args["decoder"]]).to(device)
    model.load_state_dict(ck["model"])
    fitter = LatentFitter(args["steps"], model.project_in.out_features,
                          latent_consistency=args.get("latent_consistency", 0.0)).to(device)
    fitter.load_state_dict(ck["fitter"])
    for init in res:
        d, _ = evaluate(model, fitter, data, data["idx_val"], K_max, init)
        res[init].append(d.nanmean((1, 2)).cpu() * 100)
        if init == "atlas":
            per_class.append(d[args["steps"]].nanmean(0).cpu() * 100)
    print(f"{f}: encoder @{args['steps']} {res['encoder'][-1][args['steps']]:.2f} | "
          f"atlas @{args['steps']} {res['atlas'][-1][args['steps']]:.2f}", flush=True)

print(f"\nvalidation Dice (%), mean +- std over {len(a.ckpts)} checkpoint(s)")
for init, v in res.items():
    v = torch.stack(v)
    print(f"{init:7s} " + "  ".join(f"@{k} {v[:, k].mean():.1f}+-{(v[:, k].std() if len(v) > 1 else 0.0):.1f}" for k in a.steps))
pc = torch.stack(per_class).mean(0)
print("atlas, per class: " + "  ".join(f"{c} {x:.1f}" for c, x in zip(CLASSES, pc)))
