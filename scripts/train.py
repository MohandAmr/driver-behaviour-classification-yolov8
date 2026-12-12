"""Fine-tune a pretrained YOLOv8 classification model on the prepared dataset.

    python scripts/train.py --data data/processed --model yolov8s-cls.pt --epochs 40
"""

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed", help="folder with train/ val/ test/")
    ap.add_argument("--model", default="yolov8s-cls.pt",
                    help="pretrained checkpoint: yolov8n/s/m/l/x-cls.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=10, help="early stopping patience")
    ap.add_argument("--device", default=None, help="e.g. 0, cpu (default: auto)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--project", default="runs/train")
    ap.add_argument("--name", default="driver_behaviour")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        # Absolute path: newer Ultralytics versions nest a relative project
        # folder under runs/classify/, which breaks the documented weights path.
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        # The in-car camera is fixed, so a mirrored image is a view the model
        # will never see at test time, and it swaps which hand holds the phone.
        fliplr=0.0,
        # Lighting in a car changes a lot (day, night, tunnels, sun glare).
        hsv_v=0.4,
        hsv_s=0.5,
        erasing=0.3,
    )
    print(f"\nBest weights: {model.trainer.best}")


if __name__ == "__main__":
    main()
