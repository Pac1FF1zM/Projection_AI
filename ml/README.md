# ML-пайплайн: классификатор кропа руки

Всё запускается **из корня репозитория**; пути в конфиге — тоже от корня.

## Окружение

```bash
python -m venv experiments/.venv-ml
experiments/.venv-ml/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
experiments/.venv-ml/Scripts/python -m pip install -r ml/requirements.txt
experiments/.venv-ml/Scripts/python ml/check_env.py --need-gb 400      # E0.6: GPU, sm_120, место, шаг с AMP
```

Сборка PyTorch с CUDA 12.8 поддерживает и RTX 5070 (`sm_120`), и RTX 30xx/40xx.

## Данные

1. Аннотации HaGRIDv2 (719 МБ) → распаковать в `experiments/data/hagrid_test/ann` (или свой путь в конфиге).
2. Картинки 512px — **не обязательно качать 119 ГБ целиком**: `fetch_subset.py` берёт из архива только нужные картинки по частям (HTTP Range), сохраняя сплит по `user_id`:

```bash
python ml/fetch_subset.py --ann <аннотации> --out <папка> --classes palm,stop,fist,like,no_gesture --per-split train=200,val=50,test=50 --workers 16
```

Один поток с сервера HaGRID — ~120 КБ/с, поэтому всё качается параллельно.

## Пайплайн

| Шаг | Скрипт | Гейт |
|---|---|---|
| Манифест | `build_manifest.py` | ни один `user_id` не встречается в двух сплитах |
| Кропы | `make_crops.py` | режет как C++ (`bbox_expand` 1.35, квадрат, обрезка по кадру, 224 px) |
| Переобучение | `train.py --overfit 50` | loss → ~0 на 50 примерах |
| Обучение | `train.py` | best/last по macro-F1 на валидации, чекпоинт перезагружается |
| Оценка | `evaluate.py [--sim-px N]` | калибровка T на валидации, тест один раз, группы классов, матрица ошибок |
| Экспорт | `export_onnx.py` | ONNX = PyTorch (max \|Δ\|, top-1) |

```bash
python ml/build_manifest.py --config ml/configs/smoke.yaml
python ml/make_crops.py     --config ml/configs/smoke.yaml
python ml/train.py          --config ml/configs/smoke.yaml --overfit 50
python ml/train.py          --config ml/configs/smoke.yaml
python ml/evaluate.py       --config ml/configs/smoke.yaml
python ml/evaluate.py       --config ml/configs/smoke.yaml --sim-px 28     # «дальняя» рука
python ml/export_onnx.py    --config ml/configs/smoke.yaml
```

Результаты — в `run_dir` из конфига (`experiments/runs/...`, не в git): `log.csv`, `best.pt`, `eval.json`, `classifier.onnx`, `classifier_onnx.json`.

## Для C++ рантайма

- Модель отдаёт **логиты** всех классов; вход 1×3×224×224, RGB, mean/std ImageNet.
- `export_onnx.py` пишет `cpp_config.json` — готовый блок для C++ `config.json`: `classifier` (с `temperature` из калибровки, `bbox_expand: 1.35`, `square_crop: true`), `classes` в порядке обучения и `class_groups` (для E5.2). Порядок шагов: `evaluate.py` → `export_onnx.py`.
- **Температура обязательна.** Из-за label smoothing модель занижает уверенность (в пробном прогоне T ≈ 0,5); без неё вероятности почти не доходят до порогов C++ (0,85–0,92).
- Пороги срабатывания задаются по **откалиброванным** вероятностям.
- Балансировка классов — `train.balance_power` в конфиге (1 — поровну): в HaGRID `no_gesture` в разы больше остальных.
