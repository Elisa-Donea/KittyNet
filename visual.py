import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

import distortions as dist
from helper import AREA, CONDS, DEVICE, infer, normalise
from data import Paintings
from model import load_model

ALPHA, LOW = 0.6, 0.3

p = argparse.ArgumentParser()
p.add_argument("image")
p.add_argument("--ckpt", default="best.pt")
p.add_argument("--perturb", choices=list(CONDS))
p.add_argument("--strength", type=float, default=5)
p.add_argument("--region", default="most", choices=["most", "least", "random", "random2", "matched"])
p.add_argument("--stats", default="style_stats.pt")
p.add_argument("--save")
args = p.parse_args()

model, classes = load_model(args.ckpt, DEVICE)
x = Paintings([(args.image, 0)], dist.TF)[0][0][None]
probs, maps = infer(model, normalise(x))
attn = maps.mean(1)

if args.perturb:
    op, smax, _, target = CONDS[args.perturb]
    kw = {}
    if target:
        y = classes.index(next(part for part in Path(args.image).parts if part in classes))
        tgt = probs[0].topk(2).indices[1] if target == "target_runnerup" else \
            (y + torch.randint(1, len(classes), (), generator=torch.Generator().manual_seed(0))) % len(classes)
        kw["style_stats"] = torch.load(args.stats)["stats"][tgt][None].to(DEVICE)
    right = dist.distort(x.to(DEVICE), op, args.strength / 10 * smax, AREA, args.region, attn.to(DEVICE),
                         **kw)[0].cpu()
else:
    a = F.interpolate(attn[:, None], x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    a = a / a.amax((1, 2), keepdim=True).clamp_min(1e-8)
    heat = torch.stack([a, torch.zeros_like(a), 1 - a], 1)
    alpha = ALPHA * (a / LOW).clamp(max=1)[:, None]
    right = alpha * heat + (1 - alpha) * x

pair = Image.fromarray((torch.cat([x, right], 3)[0].permute(1, 2, 0) * 255).round().byte().numpy())
if args.save:
    pair.save(args.save)
else:
    pair.show()
