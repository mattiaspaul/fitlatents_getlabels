"""Train FLGL on JSRT: stage 1 joint pre-training, stage 2 meta-learning of the test-time latent fitting,
then evaluate on the validation split along 0..50 fitting steps from the encoder and the atlas start.

    python train_flgl.py --seed 0                                  # FLGL lean (paper, Tab. 1)
    python train_flgl.py --decoder large --seed 0                  # FLGL large (full-resolution decoder)
    python train_flgl.py --latent_consistency 0.1 --seed 0         # optional latent consistency term (Eq. 1)

Writes results/flgl_{tag}.pth (model + learned step sizes) and results/flgl_{tag}.json (Dice per step).
"""
import argparse
import json
import os
import time

import torch

from flgl import seed_all, load_jsrt, FSQAutoEncoder, LatentFitter, pretrain, meta_train, evaluate

DECODERS = {"lean": (128, 64, 32), "large": (256, 128, 64, 32)}

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/jsrt_img_and_seg.pth")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--decoder", default="lean", choices=list(DECODERS))
p.add_argument("--pre_epochs", type=int, default=150)
p.add_argument("--meta_epochs", type=int, default=30)
p.add_argument("--steps", type=int, default=5, help="K fitting steps during meta-learning")
p.add_argument("--eval_steps", type=int, default=50)
p.add_argument("--no_aug", action="store_true", help="disable geometric augmentation")
p.add_argument("--latent_consistency", type=float, default=0.0, help="> 0: initial weight lambda of Eq. 1")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default=None)
a = p.parse_args()
tag = a.tag or f"{a.decoder}_s{a.seed}"
aug = not a.no_aug

device = torch.device(a.device)
seed_all(a.seed)
data = load_jsrt(a.data, device)
model = FSQAutoEncoder(data["num_classes"], dec_ch=DECODERS[a.decoder]).to(device)
fitter = LatentFitter(a.steps, model.project_in.out_features, latent_consistency=a.latent_consistency).to(device)
n_enc, n_dec = (sum(q.numel() for q in f()) for f in (model.encoder_parameters, model.decoder_parameters))
print(f"FLGL {tag}: encoder {n_enc/1e6:.2f}M | decoder {n_dec/1e6:.2f}M parameters", flush=True)


def val0():
    return f"val Dice (encoder, no fitting) {evaluate(model, fitter, data, data['idx_val'], 0, 'encoder')[0][0].nanmean()*100:.2f}"


t0 = time.time()
hist_pre = pretrain(model, data, epochs=a.pre_epochs, aug=aug, eval_fn=val0)
t1 = time.time()
hist_meta = meta_train(model, fitter, data, steps=a.steps, epochs=a.meta_epochs, aug=aug)
t2 = time.time()

out = {"args": vars(a), "n_enc": n_enc, "n_dec": n_dec, "minutes": {"pre": (t1 - t0) / 60, "meta": (t2 - t1) / 60}}
for init in ("encoder", "atlas"):
    d, _ = evaluate(model, fitter, data, data["idx_val"], a.eval_steps, init)
    d = d.cpu() * 100
    m = d.nanmean((1, 2))
    out[init] = {"dice_per_step": m.tolist(), "per_class_per_step": d.nanmean(1).tolist()}
    print(f"{init:7s} " + " ".join(f"@{k} {m[k]:.2f}" for k in (0, 5, 15, 50) if k <= a.eval_steps), flush=True)

os.makedirs("results", exist_ok=True)
torch.save({"model": model.state_dict(), "fitter": fitter.state_dict(), "args": vars(a)}, f"results/flgl_{tag}.pth")
json.dump(out, open(f"results/flgl_{tag}.json", "w"))
print(f"pre-training {out['minutes']['pre']:.1f} min | meta-learning {out['minutes']['meta']:.1f} min")
