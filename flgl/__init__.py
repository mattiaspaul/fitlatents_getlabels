"""Fit Latents, Get Labels (FLGL): meta-learned test-time fitting of quantised latent grids for segmentation."""
import random

import numpy as np
import torch

from .data import load_jsrt, random_affine
from .model import FSQAutoEncoder, fsq_bound, fsq_round
from .fitting import LatentFitter, fit, init_latents, evaluate
from .train import pretrain, meta_train


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
