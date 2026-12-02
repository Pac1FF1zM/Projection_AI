"""Манифест: одна строка на руку (бокс) из аннотаций HaGRIDv2 для скачанных картинок.

    python ml/build_manifest.py --config ml/configs/smoke.yaml

Гейты: ни один user_id не встречается в двух сплитах; распределение классов по сплитам.
"""

import argparse
import collections
import csv
import json
import os
import sys

from common import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    d = cfg["data"]
    classes = cfg["classes"]
    ann_root = d["annotations"]
    for sub in ("hagrid_annotations", "annotations"):
        if os.path.isdir(os.path.join(ann_root, sub)):
            ann_root = os.path.join(ann_root, sub)

    rows, users = [], collections.defaultdict(set)
    for split in ("train", "val", "test"):
        split_dir = os.path.join(d["images"], split)
        if not os.path.isdir(split_dir):
            continue
        for folder in sorted(os.listdir(split_dir)):
            ann_path = os.path.join(ann_root, split, f"{folder}.json")
            if not os.path.exists(ann_path):
                print(f"[WARN] нет аннотаций {ann_path}", file=sys.stderr)
                continue
            with open(ann_path, encoding="utf-8") as f:
                ann = json.load(f)
            for fname in os.listdir(os.path.join(split_dir, folder)):
                stem = os.path.splitext(fname)[0]
                a = ann.get(stem)
                if a is None:
                    continue
                users[a["user_id"]].add(split)
                for k, (box, label) in enumerate(zip(a["bboxes"], a["labels"])):
                    if label not in classes:
                        continue
                    rows.append({"split": split, "image": os.path.join(split, folder, fname).replace("\\", "/"),
                                 "hand": k, "label": label, "x": box[0], "y": box[1], "w": box[2], "h": box[3],
                                 "user_id": a["user_id"]})

    if not rows:
        sys.exit(f"[ERROR] Не найдено ни одной руки. Проверь пути в конфиге (они от корня репозитория, "
                 f"запускать из него): images={d['images']}, annotations={ann_root}")
    os.makedirs(os.path.dirname(d["manifest"]), exist_ok=True)
    with open(d["manifest"], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    leaked = [u for u, s in users.items() if len(s) > 1]
    print(f"[MANIFEST] {len(rows)} рук, {len(users)} людей -> {d['manifest']}")
    print(f"[GATE] user_id в нескольких сплитах: {len(leaked)}" + ("  OK" if not leaked else "  ОШИБКА"))
    table = collections.Counter((r["split"], r["label"]) for r in rows)
    print(f"{'класс':<12}" + "".join(f"{s:>8}" for s in ("train", "val", "test")))
    for c in classes:
        print(f"{c:<12}" + "".join(f"{table[(s, c)]:>8}" for s in ("train", "val", "test")))
    if leaked:
        sys.exit(1)


if __name__ == "__main__":
    main()
