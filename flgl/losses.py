"""SSIM fitting loss, segmentation losses and the Dice metric."""
import torch
import torch.nn.functional as F

_WIN = {}


def _window(size, sigma, device, dtype):
    key = (size, sigma, device, dtype)
    if key not in _WIN:
        x = torch.arange(size, dtype=torch.float32) - size // 2
        g = torch.exp(-x ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        _WIN[key] = (g[:, None] @ g[None, :])[None, None].to(device=device, dtype=dtype)
    return _WIN[key]


def ssim_per_image(a, b, window_size=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    """Gaussian-window SSIM per image, averaged over channels and pixels. a, b: [B,C,H,W] -> [B].
    Always computed in fp32 (E[x^2] - mu^2 cancels catastrophically in bf16, also under autocast)."""
    with torch.autocast(device_type=a.device.type, enabled=False):
        a, b = a.float(), b.float()
        C = a.shape[1]
        w = _window(window_size, sigma, a.device, a.dtype).expand(C, 1, -1, -1)
        conv = lambda x: F.conv2d(x, w, padding=window_size // 2, groups=C)
        mu1, mu2 = conv(a), conv(b)
        s11 = conv(a * a) - mu1 ** 2
        s22 = conv(b * b) - mu2 ** 2
        s12 = conv(a * b) - mu1 * mu2
        m = ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))
        return m.flatten(1).mean(1)


def fitting_loss(img, target):
    """Test-time fitting loss per image: 1 - SSIM. [B]"""
    return 1 - ssim_per_image(img, target)


def soft_dice_loss(logits, target, num_classes, smooth=1.0):
    p = logits.softmax(1)
    t = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
    dice = (2 * (p * t).flatten(2).sum(2) + smooth) / (p.flatten(2).sum(2) + t.flatten(2).sum(2) + smooth)
    return 1 - dice[:, 1:].mean()


def objective(img, seg, target, segs, weights, num_classes):
    """Training objective (pre-training and meta-learning): class-weighted CE + soft Dice + (MSE + 1-SSIM)."""
    ce = F.cross_entropy(seg, segs, weight=weights)
    dl = soft_dice_loss(seg, segs, num_classes)
    mse = F.mse_loss(img, target)
    ss = ssim_per_image(img, target).mean()
    return ce + dl + mse + 1 - ss, dict(ce=ce.item(), dice_loss=dl.item(), mse=mse.item(), ssim=ss.item())


@torch.no_grad()
def dice_per_class(pred, gt, num_classes):
    """pred, gt: [B,H,W] long -> [B, num_classes-1] foreground Dice (NaN where a class is absent in both)."""
    out = []
    for c in range(1, num_classes):
        p, t = pred == c, gt == c
        inter = (p & t).flatten(1).sum(1).float()
        den = (p.flatten(1).sum(1) + t.flatten(1).sum(1)).float()
        out.append(torch.where(den > 0, 2 * inter / den.clamp_min(1), torch.full_like(den, float("nan"))))
    return torch.stack(out, 1)
