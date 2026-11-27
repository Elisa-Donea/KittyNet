import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

EXTENSIONS = {".jpg", ".jpeg", ".png"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TARGETS = (0.8, 0.1, 0.1)
ANONYMOUS = {"artists", "anonym_unidentified", "unidentified_artists"}

TRAIN_TF = T.Compose([
    T.Resize((512, 512)), T.RandomCrop(448), T.RandomHorizontalFlip(0.5), T.ToTensor(), T.Normalize(MEAN, STD),
])
TEST_TF = T.Compose([T.Resize((512, 512)), T.CenterCrop(448), T.ToTensor(), T.Normalize(MEAN, STD)])


class Paintings(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path)
        img.draft("RGB", (512, 512))
        return self.transform(img.convert("RGB")), label


def _hidden(name):
    return name.startswith(".") or name == "__MACOSX"


def scan(root):
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir() and not _hidden(d.name))
    index = {c: i for i, c in enumerate(classes)}
    files = sorted((p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS
                    and not any(_hidden(q) for q in p.relative_to(root).parts)),
                   key=lambda p: p.relative_to(root).parts)
    bad = [p for p in files if len(p.relative_to(root).parts) not in (3, 4)]
    if bad:
        raise ValueError("pandora18k parsing error")
    return [(p, index[p.relative_to(root).parts[0]]) for p in files], classes


def artist(path):
    name = unicodedata.normalize("NFKD", Path(path).parent.name).encode("ascii", "ignore").decode().lower()
    tokens = re.findall(r"[a-z0-9]+", name)
    return None if "_".join(tokens) in ANONYMOUS else " ".join(sorted(tokens))


def split(samples, seed=0, targets=TARGETS):
    #artist disjoint stratified split
    labels = np.array([label for _, label in samples])
    groups, gid = {}, np.empty(len(samples), dtype=int)
    for i, (path, _) in enumerate(samples):
        key = artist(path)
        gid[i] = groups.setdefault(key if key is not None else ("unidentified", i), len(groups))
    counts = np.zeros((len(groups), labels.max() + 1))
    np.add.at(counts, (gid, labels), 1)

    want = np.asarray(targets, dtype=float)[:, None] * counts.sum(0)
    weight = 1.0 / np.maximum(counts.sum(0), 1) ** 2
    have = np.zeros_like(want)

    def added_cost(g):
        return ((2 * (have - want) + counts[g]) * counts[g] * weight).sum(1)

    rng = np.random.default_rng(seed)
    assign = np.empty(len(groups), dtype=int)
    for g in np.lexsort((rng.random(len(groups)), -counts.sum(1))):
        assign[g] = added_cost(g).argmin()
        have[assign[g]] += counts[g]

    moved = True
    while moved:
        moved = False
        for g in rng.permutation(len(groups)):
            have[assign[g]] -= counts[g]
            cost = added_cost(g)
            if cost.min() < cost[assign[g]] - 1e-12:
                assign[g], moved = cost.argmin(), True
            have[assign[g]] += counts[g]

    out = ([], [], [])
    for s, sample in zip(assign[gid], samples):
        out[s].append(sample)
    return out

def loaders(root, batch_size=32, workers=8):
    samples, classes = scan(root)
    train, val, test = split(samples)

    def make(s, tf, shuffle):
        return DataLoader(Paintings(s, tf), batch_size, shuffle=shuffle, num_workers=workers,
                          pin_memory=True, persistent_workers=True, drop_last=shuffle)

    return make(train, TRAIN_TF, True), make(val, TEST_TF, False), make(test, TEST_TF, False), classes
