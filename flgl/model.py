"""Convolutional autoencoder with a finite scalar quantisation (FSQ) latent grid and image + label heads."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def fsq_bound(u, levels, eps=1e-3):
    """Continuous FSQ bound b(u): scaled tanh per channel to ~[-1, 1]. u: [..., d]."""
    levels = levels.to(u.dtype)
    half_l = (levels - 1) * (1 + eps) / 2
    offset = torch.where(levels % 2 == 0, 0.5, 0.0).to(u.dtype)
    shift = torch.atanh(offset / half_l)
    return (torch.tanh(u + shift) * half_l - offset) / torch.div(levels, 2, rounding_mode="floor")


def fsq_round(zb, levels):
    """Snap bounded values onto the FSQ grid with a straight-through gradient."""
    hw = torch.div(levels, 2, rounding_mode="floor").to(zb.dtype)
    return zb + ((zb * hw).round() / hw - zb).detach()


class ResBlock(nn.Module):
    def __init__(self, c, groups=8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(groups, c), nn.GELU(),
                                   nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(groups, c))

    def forward(self, x):
        return F.gelu(x + self.block(x))


class FSQAutoEncoder(nn.Module):
    """x [B,1,256,256] -> latent u [B,32,32,4] (before the bound) -> FSQ -> image [B,1,256,256] + logits [B,C,256,256].

    Encoder: convolutional stem (8x downsampling) + self-attention layers. Decoder: no skip connections
    (transposed convolutions, residual blocks, GroupNorm), so each image is decoded independently of the batch.
    dec_ch: one x2 upsampling per step. (128, 64, 32) = lean decoder (128^2; image via PixelShuffle, labels
    upsampled bilinearly); (256, 128, 64, 32) = large decoder (full resolution).
    """

    def __init__(self, num_classes=6, levels=(8, 5, 5, 5), dim=256, depth=4, heads=8,
                 dec_ch=(128, 64, 32), img_size=256, in_ch=1):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels), persistent=False)
        d = len(levels)
        H, W = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
        lh, lw = H // 8, W // 8
        up = 2 ** (len(dec_ch) - 1)
        assert H % (lh * up) == 0 and H // (lh * up) == W // (lw * up)
        self.subpixel = H // (lh * up)
        self.stem = nn.Sequential(nn.Conv2d(in_ch, 64, 4, 2, 1), nn.GELU(), nn.Conv2d(64, 128, 4, 2, 1), nn.GELU(),
                                  nn.Conv2d(128, dim, 4, 2, 1))
        self.pos = nn.Parameter(torch.zeros(1, lh * lw, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.project_in = nn.Linear(dim, d)
        self.project_out = nn.Linear(d, dec_ch[0])
        ups = []
        for cin, cout in zip(dec_ch[:-1], dec_ch[1:]):
            ups += [ResBlock(cin), nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.GELU()]
        self.decoder = nn.Sequential(nn.Conv2d(dec_ch[0], dec_ch[0], 3, padding=1), nn.GELU(), *ups, ResBlock(dec_ch[-1]))
        self.img_head = nn.Sequential(nn.Conv2d(dec_ch[-1], 16, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(16, in_ch * self.subpixel ** 2, 1))
        self.seg_head = nn.Sequential(nn.Conv2d(dec_ch[-1], 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, num_classes, 1))

    def encoder_parameters(self):
        return [*self.stem.parameters(), self.pos, *self.transformer.parameters(), *self.norm.parameters(),
                *self.project_in.parameters()]

    def decoder_parameters(self):
        return [*self.project_out.parameters(), *self.decoder.parameters(), *self.img_head.parameters(),
                *self.seg_head.parameters()]

    def encode(self, x):
        h = self.stem(x)
        B, D, H, W = h.shape
        h = self.transformer(h.flatten(2).transpose(1, 2) + self.pos)
        return self.project_in(self.norm(h)).view(B, H, W, -1).float()   # latents stay fp32 under autocast

    def decode(self, u, quantize=False):
        zb = fsq_bound(u.float(), self.levels)
        if quantize:
            zb = fsq_round(zb, self.levels)
        h = self.decoder(self.project_out(zb).permute(0, 3, 1, 2))
        img, seg = self.img_head(h), self.seg_head(h)
        if self.subpixel > 1:
            img = F.pixel_shuffle(img, self.subpixel)
            seg = F.interpolate(seg, scale_factor=self.subpixel, mode="bilinear", align_corners=False)
        return torch.sigmoid(img.float()), seg.float()

    def forward(self, x, quantize=True):
        return self.decode(self.encode(x), quantize)
