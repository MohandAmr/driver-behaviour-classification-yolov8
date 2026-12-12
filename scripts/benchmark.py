"""Measure per-frame inference speed of a classification checkpoint.

Feeds a camera-sized (640x480) frame through the full predict call, so the
time includes resizing and normalisation, the same work the video loop does.

    python scripts/benchmark.py --weights runs/train/driver_behaviour/weights/best.pt --device cpu
"""

import argparse
import platform
import statistics
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="yolov8s-cls.pt")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    import numpy as np
    import torch
    from ultralytics import YOLO

    model = YOLO(args.weights)
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)

    for _ in range(args.warmup):
        model.predict(frame, imgsz=args.imgsz, device=args.device, verbose=False)
    times = []
    for _ in range(args.runs):
        start = time.perf_counter()
        model.predict(frame, imgsz=args.imgsz, device=args.device, verbose=False)
        times.append((time.perf_counter() - start) * 1000)

    times.sort()
    mean = statistics.mean(times)
    p95 = times[int(0.95 * len(times)) - 1]
    print(f"{args.weights} | {args.imgsz}px | device={args.device} | torch threads={torch.get_num_threads()}")
    print(f"CPU: {platform.processor()}")
    print(f"mean {mean:.1f} ms | median {statistics.median(times):.1f} ms | p95 {p95:.1f} ms | {1000 / mean:.0f} FPS")


if __name__ == "__main__":
    main()
