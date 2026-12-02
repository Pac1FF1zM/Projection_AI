"""Обучение классификатора кропа руки.

    python ml/train.py --config ml/configs/smoke.yaml
    python ml/train.py --config ml/configs/smoke.yaml --overfit 50     # гейт: переобучается на 50 примерах

Пишет в run_dir: config.yaml, log.csv, last.pt, best.pt (по macro-F1 на валидации), meta.json.
"""

import argparse
import csv
import json
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from common import confusion, git_commit, load_config, metrics_from_cm, save_json, set_seed

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # как в C++ config.json


class LowRes:
    """Имитация дальней руки: уменьшить до 24–96 px и растянуть обратно."""

    def __init__(self, p, min_px, max_px):
        self.p, self.min_px, self.max_px = p, min_px, max_px

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        s = random.randint(self.min_px, self.max_px)
        return img.resize((s, s), Image.BILINEAR).resize(img.size, Image.BILINEAR)


class Blur:
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.5))) if random.random() < self.p else img


def build_transforms(cfg, train):
    a, size = cfg["augment"], cfg["crops"]["size"]
    if not train:
        return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                   transforms.Normalize(MEAN, STD)])
    t = [LowRes(a["lowres_p"], a["lowres_min"], a["lowres_max"]),
         transforms.RandomAffine(degrees=a["rotate"], translate=(0.06, 0.06), scale=(0.9, 1.1)),
         transforms.ColorJitter(a["brightness"], a["contrast"], a["saturation"], 0.03),
         Blur(a["blur_p"])]
    if a["hflip"]:
        t.append(transforms.RandomHorizontalFlip())  # только статика; у свайпов отражение меняет метку
    t += [transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(t)


class CropDataset(Dataset):
    def __init__(self, root, rows, classes, tf):
        self.root, self.rows, self.tf = root, rows, tf
        self.idx = {c: i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        return self.tf(img), self.idx[r["label"]]


def load_rows(cfg, split):
    with open(os.path.join(cfg["data"]["crops"], "crops.csv"), encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split and r["label"] in cfg["classes"]]


def balanced_sampler(rows, power, seed):
    """Сэмплер против перекоса классов: вес примера = 1 / (число примеров класса)^power.

    power = 1 — все классы в среднем поровну, 0.5 — мягкая балансировка, 0 — без неё.
    В HaGRID `no_gesture` в разы больше остальных: вторая рука на снимке размечена им.
    """
    counts = {}
    for r in rows:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    weights = torch.tensor([counts[r["label"]] ** -power for r in rows], dtype=torch.double)
    return WeightedRandomSampler(weights, num_samples=len(rows), replacement=True,
                                 generator=torch.Generator().manual_seed(seed)), counts


def build_model(name, n_classes, pretrained):
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif name == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    else:
        raise ValueError(f"неизвестная модель {name}")
    return m


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=amp):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--overfit", type=int, default=0, help="гейт: обучить на N примерах без аугментаций")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg["train"]
    set_seed(t["seed"])
    classes = cfg["classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(t["amp"]) and device.type == "cuda"

    train_rows, val_rows = load_rows(cfg, "train"), load_rows(cfg, "val")
    tf_train = build_transforms(cfg, train=not args.overfit)
    if args.overfit:
        random.Random(0).shuffle(train_rows)
        train_rows = val_rows = train_rows[:args.overfit]
    root = cfg["data"]["crops"]
    workers = t["num_workers"]
    power = 0.0 if args.overfit else float(t.get("balance_power", 0.0))
    sampler, counts = balanced_sampler(train_rows, power, t["seed"]) if power > 0 else (None, None)
    if counts:
        print(f"[BALANCE] power {power}: " + ", ".join(f"{c} {counts.get(c, 0)}" for c in classes))
    train_dl = DataLoader(CropDataset(root, train_rows, classes, tf_train), batch_size=t["batch_size"],
                          shuffle=sampler is None, sampler=sampler, num_workers=workers, pin_memory=True,
                          persistent_workers=workers > 0)
    val_dl = DataLoader(CropDataset(root, val_rows, classes, build_transforms(cfg, False)),
                        batch_size=t["batch_size"], num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0)  # на Windows запуск процессов загрузки — секунды на эпоху

    model = build_model(cfg["model"]["name"], len(classes), cfg["model"]["pretrained"]).to(device)
    epochs = t["overfit_epochs"] if args.overfit else t["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps = epochs * len(train_dl)
    warm = min(len(train_dl), steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(steps - warm, 1))))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.0 if args.overfit else t["label_smoothing"])
    scaler = torch.amp.GradScaler(enabled=amp)

    run_dir = cfg["run_dir"] + ("_overfit" if args.overfit else "")
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(cfg["_config_path"], os.path.join(run_dir, "config.yaml"))
    save_json({"git_commit": git_commit(), "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "torch": torch.__version__, "classes": classes, "train_samples": len(train_rows),
               "val_samples": len(val_rows), "seed": t["seed"]}, os.path.join(run_dir, "meta.json"))
    print(f"[TRAIN] {cfg['model']['name']} на {device} (AMP {amp}), train {len(train_rows)}, val {len(val_rows)}, "
          f"эпох {epochs}")

    best, log = -1.0, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=amp):
                out = model(x)
                loss = loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        train_sec = time.time() - t0
        logits, labels = predict(model, val_dl, device, amp)
        m = metrics_from_cm(confusion(labels, logits.argmax(1), len(classes)), classes)
        row = {"epoch": ep, "train_loss": round(tot / n, 4), "train_acc": round(correct / n, 4),
               "val_acc": round(m["accuracy"], 4), "val_macro_f1": round(m["macro_f1"], 4),
               "sec": round(time.time() - t0, 1), "train_img_per_s": round(n / train_sec, 1)}
        log.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        state = {"model": cfg["model"]["name"], "classes": classes, "state_dict": model.state_dict(), "epoch": ep,
                 "val_macro_f1": m["macro_f1"]}
        torch.save(state, os.path.join(run_dir, "last.pt"))
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            torch.save(state, os.path.join(run_dir, "best.pt"))
    with open(os.path.join(run_dir, "log.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)
    # проверка: чекпоинт перезагружается
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
    build_model(ck["model"], len(ck["classes"]), False).load_state_dict(ck["state_dict"])
    print(f"[DONE] лучший macro-F1 на валидации {best:.4f}; чекпоинт перезагружается. -> {run_dir}")


if __name__ == "__main__":
    main()
