import argparse
import random
import time

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from data import loaders
from model import AttentionNet

BETA = 5e-2

def upsample(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=True)


def center_loss(outputs, targets):
    return F.mse_loss(outputs, targets, reduction="sum") / outputs.size(0)


def batch_augment(images, attention_map, mode="crop", theta=0.5, padding_ratio=0.1):
    batches, _, imgH, imgW = images.size()
    attention_map = attention_map.float()

    if mode == "crop":
        crop_images = []
        for batch_index in range(batches):
            atten_map = attention_map[batch_index:batch_index + 1]
            if isinstance(theta, tuple):
                theta_c = random.uniform(*theta) * atten_map.max()
            else:
                theta_c = theta * atten_map.max()

            crop_mask = upsample(atten_map, (imgH, imgW)) >= theta_c
            nonzero_indices = torch.nonzero(crop_mask[0, 0, ...])
            height_min = max(int(nonzero_indices[:, 0].min().item() - padding_ratio * imgH), 0)
            height_max = min(int(nonzero_indices[:, 0].max().item() + padding_ratio * imgH), imgH)
            width_min = max(int(nonzero_indices[:, 1].min().item() - padding_ratio * imgW), 0)
            width_max = min(int(nonzero_indices[:, 1].max().item() + padding_ratio * imgW), imgW)

            crop_images.append(
                upsample(images[batch_index:batch_index + 1, :, height_min:height_max, width_min:width_max], (imgH, imgW)))
        return torch.cat(crop_images, dim=0)

    elif mode == "drop":
        drop_masks = []
        for batch_index in range(batches):
            atten_map = attention_map[batch_index:batch_index + 1]
            if isinstance(theta, tuple):
                theta_d = random.uniform(*theta) * atten_map.max()
            else:
                theta_d = theta * atten_map.max()

            drop_masks.append(upsample(atten_map, (imgH, imgW)) < theta_d)
        drop_masks = torch.cat(drop_masks, dim=0)
        return images * drop_masks.float()

    raise ValueError("incorrect mode")

def train_epoch(model, loader, optimizer, scaler, feature_center, log_every=50):
    model.train()
    start = time.time()
    for i, (x, y) in enumerate(loader, 1):
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):

            y_pred_raw, y_pred_aux, feature_matrix, attention_map = model(x)

            feature_center_batch = F.normalize(feature_center[y], dim=-1)
            feature_center[y] += BETA * (feature_matrix.detach() - feature_center_batch)

            with torch.no_grad():
                crop_images = batch_augment(x, attention_map[:, :1], mode="crop", theta=(0.4, 0.6), padding_ratio=0.1)
                drop_images = batch_augment(x, attention_map[:, 1:], mode="drop", theta=(0.2, 0.5))
            aug_images = torch.cat([crop_images, drop_images], dim=0)
            y_aug = torch.cat([y, y], dim=0)

            y_pred_aug, y_pred_aux_aug, _, _ = model(aug_images)

            y_pred_aux = torch.cat([y_pred_aux, y_pred_aux_aug], dim=0)
            y_aux = torch.cat([y, y_aug], dim=0)

            loss_raw = F.cross_entropy(y_pred_raw, y)
            loss_aux = F.cross_entropy(y_pred_aux, y_aux)
            loss_aug = F.cross_entropy(y_pred_aug, y_aug)
            loss_center = center_loss(feature_matrix, feature_center_batch)
            loss = loss_raw / 3. + loss_aux * 3. / 3. + loss_aug * 2. / 3. + loss_center

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if i % log_every == 0:
            print(f"  [{i}/{len(loader)}] loss {loss.item():.3f} (raw {loss_raw.item():.3f}, effect {loss_aux.item():.3f}, "
                  f"crop/drop {loss_aug.item():.3f}, centre {loss_center.item():.3f})  {time.time() - start:.0f}s",
                  flush=True)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    raw, refined, labels = [], [], []
    for x, y in loader:
        x = x.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            y_pred_raw, _, _, attention_map = model(x)
            crop_images = batch_augment(x, attention_map, mode="crop", theta=0.1, padding_ratio=0.05)
            y_pred_crop, _, _, _ = model(crop_images)
        raw.append(y_pred_raw.argmax(1).cpu())
        refined.append(((y_pred_raw + y_pred_crop) / 2.).argmax(1).cpu())
        labels.append(y)
    labels = torch.cat(labels)
    out = {}
    for name, preds in (("raw", raw), ("crop", refined)):
        preds = torch.cat(preds)
        out[name] = ((preds == labels).float().mean().item(), f1_score(labels, preds, average="macro"))
    return out


def report(m):
    return (f"raw acc {m['raw'][0]:.4f} F1 {m['raw'][1]:.4f} | raw+crop acc {m['crop'][0]:.4f} F1 {m['crop'][1]:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--reflect-pad", action="store_true")
    p.add_argument("--out", default="best.pt")
    args = p.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    torch.backends.cudnn.benchmark = True
    train_dl, val_dl, test_dl, classes = loaders(args.root, args.batch_size)
    print(f"{torch.cuda.get_device_name()} | {len(classes)} classes | train {len(train_dl.dataset)}"
          f"  val {len(val_dl.dataset)}  test {len(test_dl.dataset)} | "
          f"{'reflect' if args.reflect_pad else 'zero'} padding", flush=True)
    model = AttentionNet(len(classes), reflect_pad=args.reflect_pad).cuda()

    feature_center = torch.zeros(len(classes), model.M * model.num_features, device="cuda")

    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.9)
    scaler = torch.amp.GradScaler("cuda")

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        print(f"epoch {epoch}/{args.epochs}  lr {optimizer.param_groups[0]['lr']:.2e}", flush=True)
        train_epoch(model, train_dl, optimizer, scaler, feature_center)
        scheduler.step()
        val = evaluate(model, val_dl)
        saved = val["raw"][1] > best
        if saved:
            best = val["raw"][1]
            torch.save({"model": model.state_dict(), "classes": classes, "reflect_pad": args.reflect_pad,
                        "feature_center": feature_center.cpu()}, args.out)
        print(f"  val {report(val)}  ({time.time() - start:.0f}s){'  saved best' if saved else ''}", flush=True)

    model.load_state_dict(torch.load(args.out)["model"])
    print(f"test {report(evaluate(model, test_dl))}")


if __name__ == "__main__":
    main()
