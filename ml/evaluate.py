"""Оценка: калибровка на валидации, метрики на тесте, метрики продуктовых групп.

    python ml/evaluate.py --config ml/configs/smoke.yaml

1) temperature scaling на валидации (уверенность ≈ точность);
2) тест: accuracy, macro-F1, recall по классам, матрица ошибок, ECE до и после калибровки;
3) группы (open_hand = palm + stop, ...): вероятности классов складываются, метрики по группам.
Тест-сплит используется один раз, лучшим чекпоинтом по валидации.
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import confusion, ece, group_matrix, load_config, metrics_from_cm, save_json
from train import CropDataset, build_model, build_transforms, load_rows, predict


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, labels):
    t = torch.ones(1, requires_grad=True)
    lg, lb = torch.tensor(logits), torch.tensor(labels)
    opt = torch.optim.LBFGS([t], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / t.clamp(min=0.05), lb)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.detach().clamp(min=0.05))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sim-px", type=int, default=0,
                    help="имитация дальней руки: уменьшить тестовые кропы до N px и растянуть обратно")
    args = ap.parse_args()
    cfg = load_config(args.config)
    classes = cfg["classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(os.path.join(cfg["run_dir"], "best.pt"), map_location="cpu")
    model = build_model(ck["model"], len(classes), False)
    model.load_state_dict(ck["state_dict"])
    model.to(device)
    tf = build_transforms(cfg, False)
    root = cfg["data"]["crops"]

    def run(split):
        dl = DataLoader(CropDataset(root, load_rows(cfg, split), classes, tf), batch_size=64,
                        num_workers=cfg["train"]["num_workers"])
        return predict(model, dl, device, False)

    val_logits, val_labels = run("val")
    temp = fit_temperature(val_logits, val_labels)
    if args.sim_px:
        from torchvision import transforms
        from train import LowRes
        tf = transforms.Compose([LowRes(1.0, args.sim_px, args.sim_px), tf])
    test_logits, test_labels = run("test")
    p_raw, p_cal = softmax(test_logits), softmax(test_logits / temp)

    cm = confusion(test_labels, p_cal.argmax(1), len(classes))
    m = metrics_from_cm(cm, classes)
    gm, gnames = group_matrix(classes, cfg["groups"])
    g_true = gm[test_labels].argmax(1)
    g_prob = p_cal @ gm
    gcm = confusion(g_true, g_prob.argmax(1), len(gnames))
    g = metrics_from_cm(gcm, gnames)

    report = {"checkpoint_epoch": ck["epoch"], "temperature": temp,
              "ece_before": ece(p_raw, test_labels), "ece_after": ece(p_cal, test_labels),
              "test": m, "confusion": cm.tolist(), "groups": gnames, "group_test": g,
              "group_confusion": gcm.tolist(), "test_samples": int(len(test_labels))}
    report["sim_px"] = args.sim_px
    save_json(report, os.path.join(cfg["run_dir"], f"eval{'_px' + str(args.sim_px) if args.sim_px else ''}.json"))

    print(f"[TEST] {len(test_labels)} кропов; accuracy {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}")
    print(f"[CALIB] T = {temp:.2f}; ECE {report['ece_before']:.3f} -> {report['ece_after']:.3f}")
    weakest = sorted(m["per_class"].items(), key=lambda kv: kv[1]["f1"])[:3]
    print("[WEAKEST] " + ", ".join(f"{k} F1={v['f1']:.2f}" for k, v in weakest))
    print(f"[GROUPS] accuracy {g['accuracy']:.3f}, macro-F1 {g['macro_f1']:.3f}: " +
          ", ".join(f"{k} R={v['recall']:.2f}" for k, v in g["per_class"].items()))
    print("[CONFUSION] строки — правда, столбцы — ответ:")
    print(" " * 11 + "".join(f"{c[:6]:>7}" for c in classes))
    for i, c in enumerate(classes):
        print(f"{c[:10]:<11}" + "".join(f"{v:>7}" for v in cm[i]))


if __name__ == "__main__":
    main()
