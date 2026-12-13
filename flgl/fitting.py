"""Meta-learned test-time fitting of the latent grid (decoder frozen, image-only loss)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import ssim_per_image, fitting_loss, dice_per_class
from .model import fsq_bound, fsq_round


class LatentFitter(nn.Module):
    """Learned per-step, per-channel step sizes alpha_k (Eq. 2 of the paper), RMS-normalised gradient per image.
    Step sizes are initialised with a cosine schedule 0.2 -> 0.01; steps beyond K reuse the last step size.
    latent_consistency > 0 adds the latent consistency term (Eq. 1) with a learned weight lambda_k per step."""

    def __init__(self, n_steps=5, latent_dim=4, lr0=0.2, lr_min=0.01, latent_consistency=0.0):
        super().__init__()
        self.n_steps = n_steps
        sched = [max(lr_min, lr0 * 0.5 * (1 + math.cos(math.pi * k / n_steps))) for k in range(n_steps)]
        self.log_lr = nn.Parameter(torch.log(torch.tensor(sched))[:, None].repeat(1, latent_dim))
        self.log_cw = (nn.Parameter(torch.full((n_steps,), math.log(latent_consistency)))
                       if latent_consistency > 0 else None)

    def lr(self, k):
        return self.log_lr[min(k, self.n_steps - 1)].exp()

    def cw(self, k):
        return self.log_cw[min(k, self.n_steps - 1)].exp()

    @staticmethod
    def direction(g):
        return g / g.pow(2).mean(dim=(1, 2, 3), keepdim=True).add(1e-12).sqrt()


@torch.no_grad()
def target_code(model, target):
    """The test image's own FSQ code z_hat = round(b(E(I))), one encoder pass per image."""
    return fsq_round(fsq_bound(model.encode(target), model.levels), model.levels)


def latent_consistency(model, u, zhat):
    """Eq. 1: free movement within half a quantisation step of z_hat, squared penalty beyond it. [B]"""
    hw = torch.div(model.levels, 2, rounding_mode="floor").float()
    return F.relu((fsq_bound(u.float(), model.levels) - zhat).abs() * hw - 0.5).pow(2).mean(dim=(1, 2, 3))


def fit(model, fitter, target, u0, steps, create_graph=True, callback=None, zhat=None):
    """K fitting steps of the latent u on the image only. create_graph=True keeps the graph for meta-learning.
    callback(k, img, seg) is called for k = 0..steps. Returns (u, img, seg) after the last step."""
    u = u0 if (create_graph and u0.requires_grad) else u0.detach().requires_grad_(True)
    use_lc = zhat is not None and fitter.log_cw is not None
    for k in range(steps):
        img, seg = model.decode(u)
        if callback:
            callback(k, img, seg)
        loss = fitting_loss(img, target).sum()
        if use_lc:
            loss = loss + (fitter.cw(k) * latent_consistency(model, u, zhat)).sum()
        g, = torch.autograd.grad(loss, u, create_graph=create_graph)
        u = u - fitter.lr(k) * fitter.direction(g)
        if not create_graph:
            u = u.detach().requires_grad_(True)
    if create_graph:
        img, seg = model.decode(u)
    else:
        with torch.no_grad():
            img, seg = model.decode(u)
    if callback:
        callback(steps, img, seg)
    return u, img, seg


@torch.no_grad()
def init_latents(model, data, idx, mode="atlas", chunk=16):
    """'encoder': encoder output of the test image. 'atlas': encoder latent of the most SSIM-similar
    training image, i.e. no encoder pass on the test image."""
    model.eval()
    tgt = data["target"][idx.to(data["target"].device)]
    if mode == "encoder":
        return torch.cat([model.encode(t) for t in tgt.split(chunk)])
    tr = data["target"][data["idx_train"].to(tgt.device)]
    best = [torch.cat([ssim_per_image(r, t[None].expand(len(r), -1, -1, -1)) for r in tr.split(64)]).argmax()
            for t in tgt]
    return torch.cat([model.encode(t) for t in tr[torch.stack(best)].split(chunk)])


def evaluate(model, fitter, data, idx, steps, init="atlas", chunk=8):
    """Dice [steps+1, N, C-1] and fitting loss [steps+1, N] along the test-time fitting trajectory."""
    model.eval()
    C = data["num_classes"]
    u0_all = init_latents(model, data, idx, init)
    D, L = [], []
    for i, u0 in zip(idx.split(chunk), u0_all.split(chunk)):
        i = i.to(u0.device)
        tgt, gt = data["target"][i], data["segs"][i]
        d, l = [None] * (steps + 1), [None] * (steps + 1)

        def cb(k, img, seg):
            d[k] = dice_per_class(seg.argmax(1), gt, C)
            l[k] = fitting_loss(img.detach(), tgt)
        zhat = target_code(model, tgt) if fitter.log_cw is not None else None
        fit(model, fitter, tgt, u0, steps, create_graph=False, callback=cb, zhat=zhat)
        D.append(torch.stack(d)); L.append(torch.stack(l))
    model.train()
    return torch.cat(D, 1), torch.cat(L, 1)


@torch.no_grad()
def loo_nearest(data):
    """For every training image the most SSIM-similar OTHER training image (leave-one-out atlas start used
    during meta-learning). Returns [S]: dataset index -> neighbour index (-1 for non-training images)."""
    tgt = data["target"]
    idx = data["idx_train"].to(tgt.device)
    tr = tgt[idx]
    nbr = torch.full((tgt.shape[0],), -1, dtype=torch.long)
    for j, t in enumerate(tr):
        s = torch.cat([ssim_per_image(r, t[None].expand(len(r), -1, -1, -1)) for r in tr.split(64)])
        s[j] = -float("inf")
        nbr[idx[j].item()] = idx[s.argmax()].item()
    return nbr
