---
name: cv-training-pipeline
description: Build, fix or run a computer-vision training pipeline (image or video, e.g. YOLOv8, TSN, VideoMAE, 3D CNNs) from dataset audit through split, training, evaluation and a reproducible release, including CV hackathon submissions with organizer requirements and deadlines. Use for training/eval work on a local GPU; not for edge deployment to Jetson or for pure inference APIs.
---

# CV training pipeline

Goal: a pipeline that can be trusted — every stage checks its own output before the next
one starts, and the final number can be reproduced on a clean machine.

## Hard rules
- **Never train on data you have not audited.** Count files, classes and annotations first;
  missing raw data blocks the pipeline, it does not get "worked around".
- **Splits must be leak-free.** For video and person-based data, split by subject / scene /
  source video, never by frame or clip. Fix the split once, save it as a manifest, reuse it.
- **Never tune on the test set** (or a hackathon's hidden set). Model selection uses val only.
- **Report macro-F1 next to accuracy** for imbalanced classes, plus per-class scores;
  name the weakest classes explicitly.
- **Fit the hardware first.** Check VRAM and RAM before choosing batch size, clip length
  and resolution. If RAM is the limit, cache preprocessed frames on disk instead of in memory.
- One config file per experiment (YAML); no magic numbers in training code.

## Stages and gates
Each stage ends with a gate: a check (ideally a pytest) that must pass before moving on.

1. **Audit** — list what is actually on disk vs what the dataset should contain.
   Gate: counts match the official numbers; every annotation points to an existing file.
2. **Manifest + split** — one CSV/JSON listing every sample with label and split.
   Gate: no subject/video appears in two splits; class distribution printed per split.
3. **Data loading** — sampling, augmentation, normalization.
   Gate: save a grid of augmented samples and look at it; check label ↔ sample alignment
   on a few hand-picked items.
4. **Smoke run** — 1 epoch on a tiny subset.
   Gate: loss goes down, model can overfit ~50 samples, checkpoint saves and reloads.
5. **Full training** — log loss, val metrics, LR; keep `best` (by val macro-F1 or the
   competition metric) and `last` checkpoints.
6. **Evaluation** — on the official test split, once, with the best checkpoint.
   Gate: every test sample decoded (no silent skips); confusion matrix saved.
7. **Release** — export weights, pin requirements, write the exact run commands in README.
   Gate: a fresh venv + README commands reproduce the reported metric.

## Comparing models
Run baselines from the same manifest and the same eval script, one config each.
Put results in one table: model, params, input size, accuracy, macro-F1, FPS/latency,
VRAM. Prefer the smaller model if the metric difference is within noise.

## Hackathon mode
When the work is a competition submission:
- First write `HACKATHON_REQUIREMENTS.md`: deadline with timezone, required repo shape,
  entry-point commands, weight size limits, what is evaluated (tag/commit), deliverables
  (site, report). Quote the organizer page as the authority.
- Organizer files (`run_submission.py`, `evaluate.py`, etc.) stay **byte-for-byte unchanged**.
- Write `SUBMISSION_CHECKLIST.md` with blocking items and run it before tagging:
  clean-machine install, the exact organizer commands, `--validate-only` on sample
  predictions, all sample filenames present even when empty.
- Weights: commit if under the size limit, otherwise a download script with a fixed URL
  and SHA-256. Never ship a fallback public checkpoint while claiming it is fine-tuned.
- Leave time for packaging: stop training changes well before the deadline.

## Common failures
- Metric looks great, then collapses on test → split leakage; re-check the manifest.
- Out of memory → lower batch / clip length / resolution, use AMP (fp16), gradient
  accumulation; for RAM, disk frame cache.
- Some classes near zero F1 → check their sample count and annotation quality before
  touching the model; consider class-balanced sampling or loss weights.
- Results not reproducible → set seeds, log config + git commit hash with every run.
