"""Экспорт лучшего чекпоинта в ONNX и сверка с PyTorch на тестовых кропах.

    python ml/export_onnx.py --config ml/configs/smoke.yaml

Модель отдаёт логиты всех классов; порогов, групп и softmax внутри нет — это делает C++
(контракт v2). Вход фиксированный: 1x3x224x224, RGB, нормализация ImageNet.
"""

import argparse
import os

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from common import load_config, save_json
from train import CropDataset, build_model, build_transforms, load_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    classes, size = cfg["classes"], cfg["crops"]["size"]
    ck = torch.load(os.path.join(cfg["run_dir"], "best.pt"), map_location="cpu")
    model = build_model(ck["model"], len(classes), False)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    path = os.path.join(cfg["run_dir"], "classifier.onnx")
    torch.onnx.export(model, torch.zeros(1, 3, size, size), path, input_names=["input"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    dl = DataLoader(CropDataset(cfg["data"]["crops"], load_rows(cfg, "test")[:64], classes,
                                build_transforms(cfg, False)), batch_size=1)
    max_diff, agree, n = 0.0, 0, 0
    with torch.no_grad():
        for x, _ in dl:
            ref = model(x).numpy()
            out = sess.run(None, {"input": x.numpy()})[0]
            max_diff = max(max_diff, float(np.abs(ref - out).max()))
            agree += int(ref.argmax() == out.argmax())
            n += 1
    save_json({"onnx": path, "classes": classes, "input": [1, 3, size, size], "color": "RGB",
               "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "output": "logits",
               "max_abs_diff": max_diff, "top1_agree": f"{agree}/{n}"},
              os.path.join(cfg["run_dir"], "classifier_onnx.json"))
    print(f"[ONNX] {path} ({os.path.getsize(path) / 1e6:.1f} МБ); "
          f"PyTorch vs ONNX Runtime: max |Δ| = {max_diff:.2e}, совпадение top-1 {agree}/{n}")


if __name__ == "__main__":
    main()
