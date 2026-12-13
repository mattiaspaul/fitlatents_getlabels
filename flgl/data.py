"""JSRT/SCR data loading, fixed split and geometric augmentation."""
import math

import torch
import torch.nn.functional as F


def load_jsrt(path="data/jsrt_img_and_seg.pth", device="cpu", n_train=200, split_seed=247, class_weight_power=0.7):
    """Loads {'JSRT_img': [247,256,256], 'JSRT_seg': [247,256,256]} (see README, "Data").

    Returns a dict with
      imgs      [S,1,H,W] per-image min-max normalised to [0,1]
      target    [S,1,H,W] sqrt(imgs), the reconstruction and fitting target
      segs      [S,H,W] long labels (0 = background, 1..5 = lungs, clavicles, heart)
      weights   [C] class weights (pixel frequency^-0.7, normalised to mean 1)
      idx_train, idx_val   fixed random split 200 / 47 (torch.manual_seed(247); randperm(247))
    """
    data = torch.load(path, map_location="cpu")
    segs = data["JSRT_seg"].long()
    imgs = data["JSRT_img"].float()
    S = imgs.shape[0]
    flat = imgs.view(S, -1)
    flat = flat - flat.min(1, keepdim=True).values
    flat = flat / flat.max(1, keepdim=True).values.clamp_min(1e-8)
    imgs = flat.view_as(imgs)[:, None]

    weights = torch.bincount(segs.reshape(-1)).float().pow(-class_weight_power)
    weights = weights / weights.mean()

    torch.manual_seed(split_seed)
    perm = torch.randperm(S)
    idx_train, idx_val = perm[:n_train], perm[n_train:]
    return dict(imgs=imgs.to(device), target=imgs.sqrt().to(device), segs=segs.to(device),
                weights=weights.to(device), idx_train=idx_train, idx_val=idx_val,
                num_classes=int(segs.max()) + 1)


def random_affine(img, seg, rot_deg=10.0, scale=0.1, shift=0.05):
    """Mild geometric augmentation: rotation +-10 deg, scaling +-10 %, translation +-5 %.
    No flips, because the left/right lung and clavicle labels are side-specific."""
    B, dev = img.shape[0], img.device
    a = (torch.rand(B, device=dev) * 2 - 1) * math.radians(rot_deg)
    s = 1 + (torch.rand(B, device=dev) * 2 - 1) * scale
    t = (torch.rand(B, 2, device=dev) * 2 - 1) * shift
    theta = torch.stack([torch.stack([s * torch.cos(a), -s * torch.sin(a), t[:, 0]], 1),
                         torch.stack([s * torch.sin(a), s * torch.cos(a), t[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    img = F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)
    seg = F.grid_sample(seg[:, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0].long()
    return img, seg
