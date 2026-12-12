"""Run the model on an image, a folder of images, a video file or a webcam.

    python scripts/predict.py --weights best.pt --source photo.jpg
    python scripts/predict.py --weights best.pt --source drive.mp4 --out out.mp4
    python scripts/predict.py --weights best.pt --source 0          # webcam

For video, class probabilities are averaged over the last --smooth frames so the
label does not flicker, and an alert is shown when an unsafe behaviour lasts
longer than --alert-seconds (a mirror check is never an alert).
"""

import argparse
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_behaviour.classes import UNSAFE  # noqa: E402
from driver_behaviour.data import IMG_EXTS  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def predict_images(model, paths, imgsz, device):
    for p, r in zip(paths, model.predict(paths, imgsz=imgsz, device=device, stream=True, verbose=False)):
        top = r.probs.top5[:3]
        guesses = ", ".join(f"{model.names[i]} {float(r.probs.data[i]):.2f}" for i in top)
        print(f"{p}: {guesses}")


def predict_video(model, source, out_path, imgsz, device, smooth, alert_seconds):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"Cannot open video source {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    history = deque(maxlen=smooth)
    unsafe_frames = 0
    live = source.isdigit()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=imgsz, device=device, verbose=False)[0]
        history.append(r.probs.data.cpu().numpy())
        probs = np.mean(history, axis=0)
        label = model.names[int(probs.argmax())]
        unsafe_frames = unsafe_frames + 1 if label in UNSAFE else 0
        alert = unsafe_frames / fps >= alert_seconds

        color = (0, 0, 255) if alert else (0, 200, 0)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(frame, f"{label} {probs.max():.2f}" + ("  ALERT" if alert else ""),
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if out_path:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if live:
            cv2.imshow("Driver behaviour", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"Saved {out_path}")
    if live:
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="image, folder, video file or webcam index")
    ap.add_argument("--out", default=None, help="output video path (video sources only)")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smooth", type=int, default=8, help="frames to average over (video)")
    ap.add_argument("--alert-seconds", type=float, default=2.0)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    src = Path(args.source)
    if args.source.isdigit() or src.suffix.lower() in VIDEO_EXTS:
        predict_video(model, args.source, args.out, args.imgsz, args.device,
                      args.smooth, args.alert_seconds)
    elif src.is_dir():
        paths = sorted(str(p) for p in src.iterdir() if p.suffix.lower() in IMG_EXTS)
        predict_images(model, paths, args.imgsz, args.device)
    elif src.suffix.lower() in IMG_EXTS:
        predict_images(model, [str(src)], args.imgsz, args.device)
    else:
        sys.exit(f"Unsupported source: {args.source}")


if __name__ == "__main__":
    main()
