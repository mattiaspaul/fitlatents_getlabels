"""Stage 1: joint pre-training of the FSQ autoencoder. Stage 2: meta-learning of the test-time latent fitting."""
import math
import time
from collections import defaultdict

import torch

from .data import random_affine
from .fitting import fit, evaluate, loo_nearest, target_code
from .losses import objective

try:
    from tqdm.auto import trange
except ImportError:
    trange = range


def pretrain(model, data, epochs=150, batch_size=16, lr=3e-4, weight_decay=1e-4, aug=True, eval_every=10, eval_fn=None):
    """Joint autoencoder training (encoder, FSQ, decoder) on labels and reconstruction."""
    dev = data["target"].device
    idx, C, w = data["idx_train"], data["num_classes"], data["weights"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(len(idx) / batch_size))
    hist = defaultdict(list)
    bar = trange(epochs)
    for ep in bar:
        model.train()
        t0, sums, n = time.time(), defaultdict(float), 0
        for b in idx[torch.randperm(len(idx))].split(batch_size):
            b = b.to(dev)
            x, y = data["target"][b], data["segs"][b]
            if aug:
                x, y = random_affine(x, y)
            img, seg = model(x, quantize=True)
            loss, logs = objective(img, seg, x, y, w, C)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            for k, v in logs.items():
                sums[k] += v * len(b)
            n += len(b)
        for k in sums:
            hist[k].append(sums[k] / n)
        msg = (f"pre ep {ep:3d} ce {hist['ce'][-1]:.4f} 1-softdice {hist['dice_loss'][-1]:.4f} "
               f"ssim {hist['ssim'][-1]:.4f} ({time.time()-t0:.1f}s)")
        if hasattr(bar, "set_description"):
            bar.set_description(msg)
        if eval_fn and ((ep + 1) % eval_every == 0 or ep == epochs - 1):
            print(msg, "|", eval_fn(), flush=True)
    return dict(hist)


def meta_train(model, fitter, data, steps=5, epochs=30, batch_size=16, lr_enc=3e-5, lr_dec=1e-4, lr_fit=3e-3,
               w_init=0.1, grad_clip=1.0, p_atlas=0.5, aug=True, amp=True, eval_every=5):
    """Bi-level training: K differentiable fitting steps on the image, then the training objective on the result.
    p_atlas: fraction of meta-batches that start from the latent of the nearest OTHER training image (leave-one-out),
    the others start from the image's own encoder latent and add w_init * the objective at that start.
    amp: bf16 autocast for the network; latents, step sizes, SSIM and losses stay fp32."""
    dev = data["target"].device
    amp = amp and dev.type == "cuda"
    idx, C, w = data["idx_train"], data["num_classes"], data["weights"]
    opt = torch.optim.AdamW([{"params": model.encoder_parameters(), "lr": lr_enc},
                             {"params": model.decoder_parameters(), "lr": lr_dec},
                             {"params": fitter.parameters(), "lr": lr_fit, "weight_decay": 0.0}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(len(idx) / batch_size))
    params = list(model.parameters()) + list(fitter.parameters())
    hist = defaultdict(list)
    nbr = loo_nearest(data).to(dev) if p_atlas > 0 else None
    bar = trange(epochs)
    for ep in bar:
        model.train()
        t0, sums, n = time.time(), defaultdict(float), 0
        for b in idx[torch.randperm(len(idx))].split(batch_size):
            b = b.to(dev)
            tgt, gt = data["target"][b], data["segs"][b]
            if aug:                                    # augment the query; atlas latents stay un-augmented
                tgt, gt = random_affine(tgt, gt)
            init_out = {}
            from_atlas = nbr is not None and torch.rand(()).item() < p_atlas

            def cb(k, img, seg):
                if k == 0:
                    init_out["v"] = (img, seg)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp):
                if from_atlas:
                    with torch.no_grad():
                        u0 = model.encode(data["target"][nbr[b]])
                else:
                    u0 = model.encode(tgt)
                zhat = target_code(model, tgt) if fitter.log_cw is not None else None
                _, img, seg = fit(model, fitter, tgt, u0, steps, create_graph=True, callback=cb, zhat=zhat)
            loss, logs = objective(img, seg, tgt, gt, w, C)
            if w_init > 0 and not from_atlas:
                loss = loss + w_init * objective(*init_out["v"], tgt, gt, w, C)[0]
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step(); sched.step()
            for k, v in logs.items():
                sums[k] += v * len(b)
            n += len(b)
        for k in sums:
            hist[k].append(sums[k] / n)
        msg = (f"meta ep {ep:3d} ce {hist['ce'][-1]:.4f} 1-softdice {hist['dice_loss'][-1]:.4f} "
               f"ssim@K {hist['ssim'][-1]:.4f} ({time.time()-t0:.1f}s)")
        if hasattr(bar, "set_description"):
            bar.set_description(msg)
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            parts = []
            for init in ("encoder", "atlas"):
                d, _ = evaluate(model, fitter, data, data["idx_val"], steps, init)
                parts.append(f"{init} @0 {d[0].nanmean()*100:.2f} -> @{steps} {d[steps].nanmean()*100:.2f}")
            print(msg, "| val " + " | ".join(parts), flush=True)
    return dict(hist)
