"""Кропы рук для классификатора — ровно так, как их режет C++ рантайм.

C++ (GestureEngine::expandClamp): бокс расширяется в bbox_expand раз вокруг центра,
при square_crop — до квадрата по большей стороне, затем обрезается по границам кадра,
и уже потом растягивается до входа модели. Здесь то же самое, иначе обучение и работа
увидят разные картинки.

    python ml/make_crops.py --config ml/configs/smoke.yaml
"""

import argparse
import csv
import os

from PIL import Image

from common import load_config


def expand_clamp(x, y, w, h, img_w, img_h, k, square):
    cx, cy = x + w / 2, y + h / 2
    w, h = w * k, h * k
    if square:
        w = h = max(w, h)
    x0, y0 = round(cx - w / 2), round(cy - h / 2)
    x1, y1 = x0 + round(w), y0 + round(h)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, img_w), min(y1, img_h)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    d, c = cfg["data"], cfg["crops"]
    size = c["size"]
    out_rows, skipped = [], 0
    with open(d["manifest"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        img = Image.open(os.path.join(d["images"], r["image"])).convert("RGB")
        W, H = img.size
        box = expand_clamp(float(r["x"]) * W, float(r["y"]) * H, float(r["w"]) * W, float(r["h"]) * H,
                           W, H, c["bbox_expand"], c["square"])
        if box is None:
            skipped += 1
            continue
        crop = img.crop(box).resize((size, size), Image.BILINEAR)
        stem = os.path.splitext(os.path.basename(r["image"]))[0]
        rel = f"{r['split']}/{r['label']}/{stem}_{r['hand']}.jpg"
        dst = os.path.join(d["crops"], rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        crop.save(dst, quality=95)
        out_rows.append({"split": r["split"], "path": rel, "label": r["label"], "user_id": r["user_id"],
                         "hand_px": round(max(float(r["w"]) * W, float(r["h"]) * H))})
    with open(os.path.join(d["crops"], "crops.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[CROPS] {len(out_rows)} кропов {size}x{size} (пропущено {skipped}) -> {d['crops']}")


if __name__ == "__main__":
    main()
