# Эксперименты

## dg_eval — замер ai-forever/dynamic_gestures

Сторонний репозиторий в git не входит, его нужно склонировать рядом:

```powershell
cd experiments
git clone --depth 1 https://github.com/ai-forever/dynamic_gestures.git
py -3.10 -m venv .venv-dg
.\.venv-dg\Scripts\python.exe -m pip install -r .\dynamic_gestures\requirements.txt scipy
```

Замер (задержка, FPS и все сработавшие события в CSV):

```powershell
.\.venv-dg\Scripts\python.exe .\dg_eval\bench_dg.py --seconds 600 --out .\dg_eval\fp_run.csv
```

- `dg_eval/fp_run.csv` — 10 минут обычной работы за ПК (30.11.2026): ложные срабатывания. Выводы — в `ROADMAP.md`: раздел «Справка» и журнал результатов.
