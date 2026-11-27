import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from data import MEAN, STD, TEST_TF, Paintings, scan, split
from model import load_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MEAN, _STD = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]

AREA = 0.3
CONDS = {
    "blur": ("blur", 10, "σ, px", None),
    "noise": ("noise", 0.6, "σ, RGB in [0, 1]", None),
    "jpeg": ("jpeg", 99, "100 − JPEG quality", None),
    "desaturate": ("desaturate", 1, "s, 1 = greyscale", None),
    "hue": ("hue", 180, "rotation, °", None),
    "contrast": ("contrast", 1, "s, 1 = flat", None),
    "gamma_dark": ("gamma", 3, "ln γ", None),
    "gamma_bright": ("gamma", -3, "ln γ", None),
    "warp": ("warp", 90, "max shift, px", None),
    "shuffle": ("shuffle", 1, "fraction of cells moved", None),
    "transfer_runnerup": ("transfer", 1, "s, 1 = full Lab match", "target_runnerup"),
    "transfer_random": ("transfer", 1, "s, 1 = full Lab match", "target_random"),
}
ATTENTION = {
    "mean": "mean of the 32 attention maps",
    "grad": "grad-CAM",
}
SCORE_N = 512


@torch.no_grad()
def infer(model, x):
    device = next(model.parameters()).device

    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        logits, maps = model.visualize(x.to(device))
    return logits.float().softmax(1).cpu(), maps.float().cpu()


def normalise(x):
    return (x - _MEAN.to(x)) / _STD.to(x)


def _backbone(model, x):
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        return model.features(normalise(x)).float()


def _head(model, feats):
    f = feats.flatten(2).transpose(1, 2)
    maps = model.attentions(model.refine(f).transpose(1, 2).reshape(feats.shape))
    fm = model.bap(feats, maps)[0]
    return model.fc(fm * 100.), maps, fm


@torch.no_grad()
def attention_map(model, x, cls, kind="mean"):
    if kind == "mean":
        return infer(model, normalise(x))[1].mean(1).to(x.device)
    feats = _backbone(model, x)
    if kind == "logit":
        _, maps, fm = _head(model, feats)
        w = (fm * 100 * model.fc.weight[cls]).view(len(x), model.M, -1).sum(2)
        return (w.clamp(min=0)[:, :, None, None] * maps).sum(1)
    if kind == "grad":
        with torch.enable_grad():
            feats.requires_grad_()
            _head(model, feats)[0].gather(1, cls[:, None]).sum().backward()
        return (feats.grad.mean((2, 3), keepdim=True) * feats).sum(1).relu()
    if kind != "score":
        raise ValueError(f"attention must be one of {list(ATTENTION)}, not {kind!r}")
    out, chunk = [], 128 if x.is_cuda else 16
    for i in range(len(x)):
        A = feats[i, feats[i].var((1, 2)).topk(SCORE_N).indices]  # SCORE_N x 28 x 28
        m = F.interpolate(A[:, None], x.shape[-2:], mode="bilinear", align_corners=False)
        m = (m - m.amin((2, 3), keepdim=True)) / (m.amax((2, 3), keepdim=True) - m.amin((2, 3), keepdim=True) + 1e-8)
        p = torch.cat([_head(model, _backbone(model, x[i] * mm))[0].softmax(1)[:, cls[i]] for mm in m.split(chunk)])
        out.append((p[:, None, None] * A).sum(0).relu())
    return torch.stack(out)


def subsets(root):
    return {p.resolve(): (name, i) for name, s in zip(("train", "val", "test"), split(scan(root)[0]))
            for i, (p, _) in enumerate(s)}


def fmt(x, spec=".2f"):
    return "-" if np.isnan(x) else format(x, spec)
