"""Проверка окружения для обучения (задача E0.6): одна команда вместо ручной возни.

    python ml/check_env.py [--path <папка с данными>] [--need-gb 400]

Печатает версии, видна ли GPU, есть ли ядра под её архитектуру (для RTX 50xx — sm_120),
свободное место и делает короткий шаг обучения с AMP.
"""

import argparse
import platform
import shutil
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=".")
    ap.add_argument("--need-gb", type=float, default=400)
    args = ap.parse_args()
    ok = True

    print(f"Python {sys.version.split()[0]} · {platform.system()} {platform.release()}")
    import torch
    import torchvision

    print(f"torch {torch.__version__} · torchvision {torchvision.__version__} · CUDA сборки {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("[FAIL] GPU не видна. Нужна сборка PyTorch с CUDA (для RTX 50xx — CUDA 12.8+).")
        ok = False
    else:
        name = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        archs = torch.cuda.get_arch_list()
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {name}, {mem:.1f} ГБ, архитектура {arch}; сборка поддерживает {archs}")
        if arch not in archs and f"compute_{major}{minor}" not in archs:
            print(f"[FAIL] В этой сборке PyTorch нет ядер для {arch}: будет ошибка 'no kernel image is available'.")
            ok = False
        else:
            m = torchvision.models.resnet18(num_classes=10).cuda()
            opt = torch.optim.AdamW(m.parameters())
            scaler = torch.amp.GradScaler()
            x, y = torch.randn(32, 3, 224, 224, device="cuda"), torch.randint(0, 10, (32,), device="cuda")
            for i in range(6):
                if i == 1:
                    torch.cuda.synchronize()
                    t0 = time.time()
                with torch.autocast("cuda"):
                    loss = torch.nn.functional.cross_entropy(m(x), y)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            torch.cuda.synchronize()
            print(f"[OK] шаг обучения ResNet18 с AMP: {(time.time() - t0) / 5 * 1000:.0f} мс на батч 32 "
                  f"(~{32 * 5 / (time.time() - t0):.0f} картинок/с)")

    free = shutil.disk_usage(args.path).free / 1e9
    flag = "[OK]" if free >= args.need_gb else "[WARN]"
    print(f"{flag} свободно {free:.0f} ГБ в {args.path} (нужно {args.need_gb:.0f} ГБ для HaGRIDv2 512px, кропов и записей)")
    print("ИТОГ:", "всё готово" if ok else "есть проблемы — см. [FAIL] выше")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
