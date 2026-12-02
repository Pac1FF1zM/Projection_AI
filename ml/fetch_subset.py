"""Скачать небольшой поднабор HaGRIDv2 512px, не скачивая архив на 119 ГБ целиком.

Сервер отдаёт файл по частям (HTTP Range). Скрипт читает только оглавление zip-архива
(central directory), а затем каждую выбранную картинку — одним запросом.

    python ml/fetch_subset.py --ann <папка с аннотациями> --out <папка> \
        --classes palm,stop,fist,like,no_gesture --per-split train=200,val=50,test=50

Картинки выбираются по аннотациям HaGRIDv2 (сплит train/val/test по user_id сохраняется).
Только стандартная библиотека Python.
"""

import argparse
import json
import os
import random
import struct
import sys
import threading
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/hagridv2_512.zip"


def http_range(url, start, end, retries=4):
    """Байты [start, end] включительно."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != end - start + 1:
                raise IOError(f"получено {len(data)} байт вместо {end - start + 1}")
            return data
        except Exception:
            if attempt == retries - 1:
                raise
    return b""


class RangeFile:
    """Файловый объект поверх HTTP Range — для zipfile (читает только оглавление)."""

    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data = http_range(self.url, self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data


def load_index(url, cache_path):
    """Список файлов архива: имя → (смещение заголовка, сжатый размер, метод сжатия)."""
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    print("[INDEX] Читаю оглавление архива (один раз)...", flush=True)
    zf = zipfile.ZipFile(RangeFile(url))
    index = {i.filename: [i.header_offset, i.compress_size, i.compress_type, i.file_size]
             for i in zf.infolist() if not i.is_dir()}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(index, f)
    print(f"[INDEX] Файлов в архиве: {len(index)}", flush=True)
    return index


def fetch_member(url, entry):
    """Одна картинка одним запросом: локальный заголовок + данные."""
    offset, csize, method, size = entry
    head = http_range(url, offset, offset + 30 - 1)
    sig, *_rest = struct.unpack("<IHHHHHIIIHH", head)
    if sig != 0x04034B50:
        raise IOError("неверная сигнатура локального заголовка")
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = offset + 30 + name_len + extra_len
    data = http_range(url, start, start + csize - 1)
    if method == zipfile.ZIP_STORED:
        return data
    if method == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    raise IOError(f"метод сжатия {method} не поддержан")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="папка с распакованными аннотациями HaGRIDv2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--per-split", default="train=200,val=50,test=50")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    index = load_index(URL, os.path.join(args.out, "zip_index.json"))
    by_stem = {}
    for name in index:
        stem = os.path.splitext(os.path.basename(name))[0]
        by_stem[stem] = name

    quota = {k: int(v) for k, v in (p.split("=") for p in args.per_split.split(","))}
    rng = random.Random(args.seed)
    ann_root = args.ann
    for sub in ("hagrid_annotations", "annotations"):
        if os.path.isdir(os.path.join(ann_root, sub)):
            ann_root = os.path.join(ann_root, sub)

    jobs = []  # (split, class, stem, archive_name)
    for split, n in quota.items():
        for cls in args.classes.split(","):
            path = os.path.join(ann_root, split, f"{cls}.json")
            if not os.path.exists(path):
                print(f"[WARN] нет {path}", file=sys.stderr)
                continue
            with open(path, encoding="utf-8") as f:
                ann = json.load(f)
            stems = [s for s in ann if s in by_stem]
            missing = len(ann) - len(stems)
            rng.shuffle(stems)
            for s in stems[:n]:
                jobs.append((split, cls, s, by_stem[s]))
            print(f"[PLAN] {split}/{cls}: {min(n, len(stems))} из {len(stems)} (нет в архиве: {missing})")

    done, failed, total_bytes = 0, 0, 0
    lock = threading.Lock()

    def work(job):
        split, cls, stem, name = job
        dst = os.path.join(args.out, "images", split, cls, stem + ".jpg")
        if os.path.exists(dst):
            return 0
        data = fetch_member(URL, index[name])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(data)
        return len(data)

    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for fut in as_completed(futs):
            try:
                nbytes = fut.result()
                with lock:
                    done += 1
                    total_bytes += nbytes
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"[FAIL] {futs[fut][3]}: {e}", file=sys.stderr)
            if (done + failed) % 250 == 0:
                print(f"[GET] {done + failed}/{len(jobs)}  {total_bytes / 1e6:.0f} МБ", flush=True)
    print(f"[DONE] скачано {done}, ошибок {failed}, {total_bytes / 1e6:.0f} МБ")


if __name__ == "__main__":
    main()
