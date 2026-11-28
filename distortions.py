import math
import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", "`torch.jit.script` is deprecated", FutureWarning)

from kornia.color import lab_to_rgb, rgb_to_lab
from kornia.filters import gaussian_blur2d, sobel
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.io import decode_jpeg, encode_jpeg

from data import MEAN, STD, TEST_TF, Paintings, scan, split

TF = T.Compose(TEST_TF.transforms[:-1])
_MEAN, _STD = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]


@torch.no_grad()
def run(model, x):
    with torch.autocast("cuda", dtype=torch.float16):
        logits, maps = model.visualize((x - _MEAN.to(x)) / _STD.to(x))
    return logits.float().softmax(1), maps.float()

def _rand(seeds, shape, device, fn=torch.rand):
    return torch.stack([fn(shape, generator=torch.Generator(device).manual_seed(int(s)), device=device) for s in seeds])


def _top(score, area):
    flat = score.flatten(1)
    cut = flat.topk(round(area * flat.shape[1]), 1).values[:, -1:]
    return (flat >= cut).float().view_as(score)


def _stat(p, m, std=False):
    w = m / m.sum((2, 3), keepdim=True)
    mu = (p * w).sum((2, 3))
    return ((p - mu[..., None, None]) ** 2 * w).sum((2, 3)).sqrt() if std else mu


PROPS = {
    "hf": lambda x: (x - gaussian_blur2d(x, (13, 13), (2.0, 2.0))).pow(2).mean(1, keepdim=True),
    "edge": lambda x: sobel(x.mean(1, keepdim=True)),
    "chroma": lambda x: rgb_to_lab(x)[:, 1:].norm(dim=1, keepdim=True),
    "lum": lambda x: rgb_to_lab(x)[:, :1],
}


def region(x, attn, target, area, prop=None, seed=0, n_match=64, smooth=1.1):
    size, seeds = x.shape[-2:], torch.as_tensor(seed).expand(len(x))
    up = lambda a: F.interpolate(a[:, None].float(), size, mode="bilinear", align_corners=False)
    a = up(attn)
    most = _top(a, area)
    if target == "most":
        return most
    if target == "least":
        return _top(-a, area)

    def rand(k, avoid=0):
        r = _rand(seeds + k * 10**7, attn.shape[-2:], x.device)
        if smooth:
            r = feather(r[:, None], smooth)[:, 0]
        return _top(up(r) - 2 * avoid, area)

    if target != "matched":
        return rand({"random": 1, "random2": 2}[target])
    p, std = PROPS[prop](x), prop == "lum"
    goal = _stat(p, most, std)
    best, err = torch.zeros_like(most), torch.full_like(goal, float("inf"))
    for j in range(n_match):
        m = rand(3 + j, most)
        e = (_stat(p, m, std) - goal).abs()
        best = torch.where((e < err)[:, :, None, None], m, best)
        err = torch.minimum(e, err)
    return best


def feather(m, sigma=8.0):
    k = 2 * math.ceil(3 * sigma) + 1
    return gaussian_blur2d(m, (k, k), (sigma, sigma))


def _v(s):
    return s.view(-1, 1, 1, 1)


def blur(x, s, m, seeds):
    s = s.clamp(min=1e-3)
    k = 2 * math.ceil(3 * float(s.max())) + 1
    return gaussian_blur2d(x, (k, k), s[:, None].expand(-1, 2))


def noise(x, s, m, seeds):
    return (x + _v(s) * _rand(seeds, x.shape[1:], x.device, torch.randn)).clamp(0, 1)


def jpeg(x, s, m, seeds):
    u = (x * 255).round().byte().cpu()
    return torch.stack([decode_jpeg(encode_jpeg(i, quality=100 - round(float(q)))) for i, q in zip(u, s)]).to(x) / 255


def desaturate(x, s, m, seeds):
    lab = rgb_to_lab(x)
    return lab_to_rgb(torch.cat([lab[:, :1], lab[:, 1:] * (1 - _v(s))], 1))


def hue(x, s, m, seeds):
    L, a, b = rgb_to_lab(x).split(1, 1)
    t = _v(s).deg2rad()
    return lab_to_rgb(torch.cat([L, a * t.cos() - b * t.sin(), a * t.sin() + b * t.cos()], 1))


def contrast(x, s, m, seeds):
    L, ab = rgb_to_lab(x).split([1, 2], 1)
    mu = _stat(L, m)[..., None, None]
    return lab_to_rgb(torch.cat([mu + (1 - _v(s)) * (L - mu), ab], 1))


def gamma(x, s, m, seeds):
    L, ab = rgb_to_lab(x).split([1, 2], 1)
    return lab_to_rgb(torch.cat([100 * (L / 100).clamp(min=0) ** _v(s).exp(), ab], 1))


def warp(x, s, m, seeds, cell=32):
    B, _, H, W = x.shape
    d = F.interpolate(_rand(seeds, (2, H // cell, W // cell), x.device, torch.randn), (H, W), mode="bicubic",
                      align_corners=False)
    d = d / d.abs().amax((1, 2, 3), keepdim=True) * _v(s)
    base = F.affine_grid(torch.eye(2, 3, device=x.device).expand(B, 2, 3), x.shape, align_corners=False)
    grid = base + (d * 2 / torch.tensor([W, H], device=x.device)[:, None, None]).permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)


def shuffle(x, s, m, seeds, cell=32):
    B, C, H, W = x.shape
    h, w = H // cell, W // cell
    cells = x.reshape(B, C, h, cell, w, cell).permute(0, 2, 4, 1, 3, 5).reshape(B, h * w, C, cell, cell)
    inside = F.avg_pool2d(m, cell).flatten(1) > 0.5
    idx = torch.arange(h * w, device=x.device).repeat(B, 1)
    for i in range(B):
        cand = inside[i].nonzero()[:, 0]
        g = torch.Generator(x.device).manual_seed(int(seeds[i]))
        pick = cand[torch.randperm(len(cand), generator=g, device=x.device)[:round(float(s[i]) * len(cand))]]
        idx[i, pick] = pick.roll(1)
    out = cells[torch.arange(B, device=x.device)[:, None], idx]
    return out.reshape(B, h, w, C, cell, cell).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)


def transfer(x, s, m, seeds, style_stats):
    lab = rgb_to_lab(x)
    mu, sd = _stat(lab, m)[..., None, None], _stat(lab, m, std=True)[..., None, None]
    full = (lab - mu) / (sd + 1e-6) * style_stats[:, 1, :, None, None] + style_stats[:, 0, :, None, None]
    return lab_to_rgb(lab + _v(s) * (full - lab))


OPS = {
    "blur": (blur, "hf"), "noise": (noise, "hf"), "jpeg": (jpeg, "hf"),
    "desaturate": (desaturate, "chroma"), "hue": (hue, "chroma"), "transfer": (transfer, "chroma"),
    "contrast": (contrast, "lum"), "gamma": (gamma, "lum"),
    "warp": (warp, "edge"), "shuffle": (shuffle, "edge"),
}

def distort(x, op, strength, area, target, attn, seed=0, sigma=8.0, **kw):
    f, prop = OPS[op]
    s = torch.as_tensor(strength, dtype=torch.float, device=x.device).expand(len(x))
    seeds = torch.as_tensor(seed).expand(len(x))
    hard = region(x, attn, target, area, prop, seeds)
    m = feather(hard, sigma)
    p, std = PROPS[prop](x), prop == "lum"
    meta = dict(op=op, strength=s, area=area, target=target, seed=seeds, prop=prop,
                prop_region=_stat(p, hard, std)[:, 0], prop_attended=_stat(p, region(x, attn, "most", area), std)[:, 0])
    return m * f(x, s, m, seeds, **kw) + (1 - m) * x, m, meta


@torch.no_grad()
def style_stats(root, out="style_stats.pt", device="cuda", batch_size=16, workers=8):
    samples, classes = scan(root)
    sums, counts = torch.zeros(len(classes), 2, 3, device=device), torch.zeros(len(classes), device=device)
    for x, y in DataLoader(Paintings(split(samples)[0], TF), batch_size, num_workers=workers):
        lab, y = rgb_to_lab(x.to(device)).flatten(2), y.to(device)
        sums.index_add_(0, y, torch.stack([lab.mean(2), lab.std(2)], 1))
        counts.index_add_(0, y, torch.ones(len(y), device=device))
    torch.save({"stats": (sums / counts[:, None, None]).cpu(), "classes": classes}, out)
