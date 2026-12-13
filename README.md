# Fit Latents, Get Labels (FLGL)

**Meta-learned test-time fitting of quantised latent grids for segmentation**

Mattias P. Heinrich, Julien Oster, Nora Vogt. *Bildverarbeitung für die Medizin (BVM) 2027*

This repository contains the official PyTorch implementation of FLGL. FLGL segments an unseen image without
running a feed-forward segmentation network on it. Instead, it fits a compact, quantised latent grid to the
image's pixels at test time, and reads the labels from a frozen decoder.

![FLGL concept](figures/concept.png)

## Idea in brief

Implicit neural representations (INRs) can segment an image by fitting a network to its pixels at test time
(*fit pixels, get labels*). The labels come from a segmentation head that was trained jointly with the image
head. Meta-learning makes this fitting effective. However, unrolling the fitting through coordinate-based networks
uses a lot of memory, and adapting all weights at test time tends to drift away from plausible anatomy.

FLGL changes **what** is fitted. A convolutional autoencoder with a **finite scalar quantisation (FSQ)** bottleneck
is trained jointly on images and labels. At test time **only its spatial latent grid** (32×32×4 for 256² images,
about 10 kbit) is updated for *K* steps, to reconstruct the image (1−SSIM). The decoder stays frozen. The fitting
procedure itself is meta-learned: decoder, encoder and per-step, per-channel step sizes are trained on the label
loss obtained *after* the *K* fitting steps.

1. **Pre-training (stage 1):** encoder → FSQ latent grid → convolutional decoder with an image head and a label
   head. The loss is class-weighted cross-entropy + soft Dice on the labels, and MSE + (1−SSIM) on the
   reconstruction.
2. **Test-time fitting:** starting from a latent *u*⁽⁰⁾, take *K* steps
   *u* ← *u* − α<sub>k</sub> ⊙ *g* / rms(*g*), where *g* = ∇<sub>u</sub> [1 − SSIM(D<sup>img</sup>(b(*u*)), *I*)].
   Then read the labels as argmax D<sup>seg</sup>(b(*u*⁽ᴷ⁾)). Two starts are possible:
   - **encoder start:** the encoder output of the test image;
   - **atlas start:** the latent of the most SSIM-similar *training* image. No encoder pass is run on the test
     image.
3. **Meta-learning (stage 2):** decoder, encoder and step sizes α<sub>k</sub> are trained with the stage-1 loss
   evaluated after *K* = 5 differentiable fitting steps. Half of the meta-batches start from the latent of the
   nearest *other* training image (leave-one-out), so that meta-training sees atlas-like starting points.

Because the fitted variable is a small, bounded and quantised grid, and not the network weights, FLGL:

- needs up to 6× less meta-training memory;
- runs fitting steps 2–3× faster than coordinate-based INRs;
- stays stable when fitting runs well beyond the *K* steps used during training.

## Results (JSRT chest radiographs)

Mean foreground Dice (%) over both lungs, both clavicles and the heart on the 47 validation images. Values are
mean ± std over three seeds, after *k* fitting steps. Cost is measured per image on an RTX A4000 in bfloat16.

| method | decoder params | ms / step | meta-train GB | encoder @5 | atlas @5 | atlas @50 |
|---|---|---|---|---|---|---|
| SegResNet (supervised reference) | 0.89M | – | – | 94.3 ± 0.0 | – | – |
| FPGL (Vyas et al., MICCAI 2025) | 0.40M | 5.0 | 4.9 | – | 85.7 ± 0.1 | 83.8 ± 0.4 |
| global-latent INR (CINA/NISF-like) | 1.06M | 5.5 | 6.2 | – | 84.2 ± 0.1 | 85.6 ± 0.1 |
| grid-latent INR (CINeMA-like) | 1.06M | 8.0 | 8.7 | – | 85.7 ± 0.1 | 87.1 ± 0.1 |
| **FLGL lean (this repository)** | **0.71M** | **2.5** | **1.4** | **91.8 ± 0.2** | **90.6 ± 0.4** | **91.3 ± 0.2** |

The comparison methods were re-implemented under an identical protocol (reconstruction target, fitting loss,
training objective, augmentation, *K* = 5, last epoch reported, no checkpoint selection). They are **not** part of
this repository.

![Fitting curves](figures/fitting_curves.png)

*Validation Dice over test-time fitting steps from the atlas start. The dashed line marks the K = 5 steps used in
meta-training. (a) Mean ± std over three seeds: FLGL stays stable beyond the trained steps, whereas FPGL
oscillates. (b) Single seed without augmentation: unbounded latents drift with extended fitting, while FSQ latents
remain stable.*

![Qualitative results](figures/qualitative.png)

*Atlas starts (no encoder at test time) after five fitting steps: the median validation case (top) and the case
with the largest difference to FPGL (bottom). The atlas start decodes the latent of the most similar training
image. FLGL corrects it by fitting the latent to the image only.*

## Installation

```bash
git clone https://github.com/mattiaspaul/fitlatents_getlabels.git
cd fitlatents_getlabels
pip install -r requirements.txt     # PyTorch >= 2.1, numpy, Pillow, tqdm
```

The code is pure PyTorch, with no custom CUDA kernels. Meta-learning uses bfloat16 autocast on CUDA GPUs
(Ampere or newer recommended). Latents, step sizes and all losses stay in fp32.

## Data

We use the public [JSRT database](http://db.jsrt.or.jp/eng.php) (247 chest radiographs; Shiraishi et al., AJR
2000) with the SCR reference segmentations (van Ginneken et al., MedIA 2006). We do not redistribute the JSRT images, so please download the 247 original
`.IMG` files (2048×2048, 12 bit) from the JSRT website. The **labels are included** in this repository as
[`data/jsrt_scr_labels_256.npz`](data/README.md): the exact 256×256 label maps used in the paper, derived from the
SCR masks, which are licensed under CC BY 4.0 ([Zenodo](https://doi.org/10.5281/zenodo.7056076)). Build the single
data file used by the code with

```bash
python prepare_jsrt.py --jsrt /path/to/jsrt_IMG_files      # writes data/jsrt_img_and_seg.pth
```

The file contains

```python
{"JSRT_img": FloatTensor[247, 256, 256],   # Lanczos-resampled radiographs (original 12-bit intensity scale)
 "JSRT_seg": FloatTensor[247, 256, 256],   # labels 0 background, 1 right lung, 2 left lung,
                                           #        3 right clavicle, 4 left clavicle, 5 heart
                                           # (patient right = image left; clavicles drawn on top of the lungs)
 "names": [...]}                           # image order: SCR fold1 (odd numbers), then fold2 (even numbers)
```

The image order matters, because the fixed split is drawn by index. The script uses the SCR fold order (JPCLN001,
JPCLN003, …, JPCNN093, then JPCLN002, …, JPCNN092) and checks the label file against it and against its checksum.
`flgl/data.py` then applies per-image min-max normalisation, uses square-root intensities as the reconstruction
target, and draws the fixed random split into 200 training and 47 validation images with
`torch.manual_seed(247); torch.randperm(247)`.

We checked the image preprocessing against the data used for the paper on a subset of images. The order is
identical, and the intensities agree to within 1–3 of about 4400 grey levels, except for the outermost one to two
pixel rows and columns, where the resampler treats image borders slightly differently. If you prefer to build
the labels yourself from the original SCR `.gif` masks, add `--scr /path/to/scr_masks`. That option was not checked
against the shipped labels.

## Reproducing the results

Train FLGL lean with three seeds. Each run takes about 15 minutes on a single recent GPU: about 6 min
pre-training (150 epochs) and 9 min meta-learning (30 epochs).

```bash
for s in 0 1 2; do python train_flgl.py --seed $s; done
python evaluate.py results/flgl_lean_s0.pth results/flgl_lean_s1.pth results/flgl_lean_s2.pth
```

`train_flgl.py` saves the model and the learned step sizes to `results/flgl_{tag}.pth`, and Dice after 0–50
fitting steps from both starts to `results/flgl_{tag}.json`. `evaluate.py` reports, for the lean decoder,
approximately:

```
encoder @0 90.3+-0.4  @5 91.8+-0.2  @15 91.5+-0.2  @50 91.6+-0.1
atlas   @0 66.2+-0.1  @5 90.6+-0.4  @15 91.0+-0.3  @50 91.3+-0.2
```

Expect differences of a few tenths of a Dice point, because GPU kernels (bilinear upsampling, attention) are not
bit-wise deterministic.

Further options:

| command | what it does |
|---|---|
| `python train_flgl.py --decoder large` | full-resolution *large* decoder (2.86M parameters) instead of the lean one |
| `python train_flgl.py --latent_consistency 0.1` | adds the latent consistency term (Eq. 1 of the paper): the test image's own FSQ code serves as a second fitting target, at the cost of one encoder pass per image |
| `python train_flgl.py --no_aug` | without geometric augmentation (rotation ±10°, scaling ±10 %, translation ±5 %) |
| `python evaluate.py ... --steps 0 5 15 50 100` | evaluate any number of fitting steps (step sizes beyond *K* reuse the last learned step size) |

### Using FLGL in your own code

```python
import torch
from flgl import load_jsrt, FSQAutoEncoder, LatentFitter, init_latents, fit

data = load_jsrt("data/jsrt_img_and_seg.pth", "cuda")
ck = torch.load("results/flgl_lean_s0.pth")
model = FSQAutoEncoder(data["num_classes"], dec_ch=(128, 64, 32)).cuda().eval()
model.load_state_dict(ck["model"])
fitter = LatentFitter(5, 4).cuda(); fitter.load_state_dict(ck["fitter"])

idx = data["idx_val"][:4]
u0 = init_latents(model, data, idx, mode="atlas")              # no encoder pass on the test images
u, img, seg = fit(model, fitter, data["target"][idx.cuda()], u0, steps=15, create_graph=False)
labels = seg.argmax(1)                                          # [4, 256, 256]
```

## Repository structure

```
flgl/model.py     FSQ bound/rounding, convolutional autoencoder (encoder E, decoder D with image and label heads)
flgl/fitting.py   learned step sizes, test-time latent fitting, atlas selection, evaluation
flgl/train.py     stage 1 joint pre-training, stage 2 meta-learning
flgl/losses.py    SSIM, soft Dice, training objective, Dice metric
flgl/data.py      JSRT loading, fixed split, geometric augmentation
prepare_jsrt.py   builds data/jsrt_img_and_seg.pth from the original JSRT images and the shipped labels
data/             SCR-derived 256x256 labels used in the paper (CC BY 4.0, see data/README.md)
train_flgl.py     training + evaluation script
evaluate.py       evaluation of saved checkpoints over seeds
```

## Citation

```bibtex
@inproceedings{heinrich2027flgl,
  author    = {Heinrich, Mattias P. and Oster, Julien and Vogt, Nora},
  title     = {Fit Latents, Get Labels: Meta-Learned Test-Time Fitting of Quantised Latent Grids for Segmentation},
  booktitle = {Bildverarbeitung f{\"u}r die Medizin 2027},
  publisher = {Springer},
  year      = {2027}
}
```

## Acknowledgement

This work was supported by the PROCOPE 2025 programme through the project MICROVOLT (DAAD project 57756285;
PHC PROCOPE project 53020YJ).
