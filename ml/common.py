"""Общие функции ML-пайплайна: конфиг, сиды, метрики, группы классов."""

import json
import os
import random
import subprocess

import numpy as np
import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = path
    return cfg


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def metrics_from_cm(cm, names):
    """accuracy, macro-F1, recall/precision/F1 по классам."""
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    present = support > 0
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {
            names[i]: {"recall": float(recall[i]), "precision": float(precision[i]), "f1": float(f1[i]),
                       "support": int(support[i])}
            for i in range(len(names))
        },
    }


def ece(probs, labels, bins=15):
    """Expected Calibration Error — насколько уверенность модели совпадает с точностью."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def group_matrix(classes, groups):
    """Матрица классы → группы. Классы вне групп уходят в группу 'nothing'."""
    names = list(groups.keys())
    if "nothing" not in names:
        names.append("nothing")
    m = np.zeros((len(classes), len(names)), dtype=np.float32)
    for i, c in enumerate(classes):
        g = next((g for g, members in groups.items() if c in members), "nothing")
        m[i, names.index(g)] = 1.0
    return m, names


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
