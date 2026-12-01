"""Benchmark for ai-forever/dynamic_gestures on this laptop.

Runs the original MainController on webcam frames for N seconds and logs:
- camera FPS, model processing time per frame (median / p95), effective FPS;
- every dynamic event the controller fires (to count false swipes during normal work).

Usage (from the experiments folder):
    .venv-dg\\Scripts\\python.exe dg_eval\\bench_dg.py --seconds 600 --out dg_eval\\fp_run.csv
Press q in the window to stop early. Use --no-window to run without preview.
"""

import argparse
import csv
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent / "dynamic_gestures"
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402

from main_controller import MainController  # noqa: E402
from utils import Event  # noqa: E402

# The demo keeps these actions set while dragging; count them once per start.
STICKY = {Event.DRAG, Event.DRAG2, Event.DRAG3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--out", type=str, default=None, help="CSV with fired events")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit("Camera not available")

    controller = MainController(
        str(REPO / "models" / "hand_detector.onnx"), str(REPO / "models" / "crops_classifier.onnx")
    )

    proc_ms, frame_times, events = [], [], []
    frames_with_hand = 0
    sticky_seen = {}
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < args.seconds:
        ok, frame = cap.read()
        if not ok:
            continue
        now = time.perf_counter()
        frame_times.append(now)
        frame = cv2.flip(frame, 1)

        s = time.perf_counter()
        bboxes, ids, labels = controller(frame)
        proc_ms.append((time.perf_counter() - s) * 1000)
        if bboxes is not None and len(bboxes):
            frames_with_hand += 1

        for trk in controller.tracks:
            action = trk["hands"].action
            key = id(trk)
            if action is None:
                sticky_seen.pop(key, None)
                continue
            if action in STICKY:
                if sticky_seen.get(key) == action:
                    continue
                sticky_seen[key] = action
            else:
                trk["hands"].action = None
            events.append((round(now - t0, 2), action.name))
            print(f"{now - t0:7.1f}s  {action.name}", flush=True)

        if not args.no_window:
            cv2.putText(frame, f"{time.perf_counter() - t0:.0f}/{args.seconds:.0f}s  events: {len(events)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("dynamic_gestures benchmark (q = stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    elapsed = time.perf_counter() - t0
    cap.release()
    cv2.destroyAllWindows()

    n = len(proc_ms)
    if n < 2:
        sys.exit("Too few frames captured")
    intervals = [b - a for a, b in zip(frame_times, frame_times[1:])]
    p95 = sorted(proc_ms)[int(0.95 * (n - 1))]
    print("\n=== Summary ===")
    print(f"duration: {elapsed:.1f} s, frames: {n}, frames with a hand: {frames_with_hand}")
    print(f"loop FPS (camera + model): {1 / statistics.mean(intervals):.1f}")
    print(f"model time per frame: median {statistics.median(proc_ms):.1f} ms, p95 {p95:.1f} ms "
          f"(model-only FPS ~{1000 / statistics.median(proc_ms):.0f})")
    print(f"events fired: {len(events)} ({len(events) / elapsed * 600:.1f} per 10 min)")
    for name, c in Counter(e[1] for e in events).most_common():
        print(f"  {name}: {c}")

    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t_sec", "event"])
            w.writerows(events)
        print(f"events saved to {args.out}")


if __name__ == "__main__":
    main()
