"""Evaluate a trained model on the held-out test split and write a report:
per-class precision / recall / F1, a confusion matrix, the most common
confusions and a grid of the most confident mistakes.

    python scripts/evaluate.py --weights runs/train/driver_behaviour/weights/best.pt
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_behaviour.data import IMG_EXTS  # noqa: E402
from driver_behaviour.metrics import (  # noqa: E402
    confusion, per_class_report, plot_confusion_matrix, save_failure_grid, summary, top_confusions,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    names = [model.names[i] for i in range(len(model.names))]
    index = {n: i for i, n in enumerate(names)}

    split_dir = Path(args.data) / args.split
    paths, y_true = [], []
    for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        if cls_dir.name not in index:
            sys.exit(f"Class '{cls_dir.name}' in {split_dir} is not known to the model")
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                paths.append(p)
                y_true.append(index[cls_dir.name])
    if not paths:
        sys.exit(f"No images found in {split_dir}")

    y_pred, failures = [], []
    for path, t, r in zip(paths, y_true,
                          model.predict(paths, imgsz=args.imgsz, device=args.device,
                                        stream=True, verbose=False)):
        p = int(r.probs.top1)
        y_pred.append(p)
        if p != t:
            failures.append({"path": str(path), "true": names[t], "pred": names[p],
                             "conf": float(r.probs.top1conf)})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = per_class_report(y_true, y_pred, names)
    overall = summary(y_true, y_pred, names)
    cm = confusion(y_true, y_pred, len(names))
    confusions = top_confusions(cm, names, k=5)

    with open(out / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "f1", "support"])
        w.writeheader()
        w.writerows(rows)
    with open(out / "failures.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "true", "pred", "conf"])
        w.writeheader()
        w.writerows(sorted(failures, key=lambda x: x["conf"], reverse=True))
    (out / "summary.json").write_text(json.dumps(
        {**overall, "top_confusions": confusions}, indent=2), encoding="utf-8")
    plot_confusion_matrix(cm, names, out / "confusion_matrix.png")
    save_failure_grid(failures, out / "failure_cases.png")

    lines = [
        f"# Evaluation on the {args.split} split",
        "",
        f"- Images: {overall['n_images']}",
        f"- Top-1 accuracy: {overall['accuracy']:.3f}",
        f"- Macro F1: {overall['macro_f1']:.3f}",
        "",
        "| Class | Precision | Recall | F1 | Images |",
        "|---|---|---|---|---|",
        *[f"| {r['class']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['support']} |"
          for r in rows],
        "",
        "## Most common confusions",
        "",
        *[f"- {c['true']} -> {c['pred']}: {c['count']} images "
          f"({c['share_of_true']:.0%} of {c['true']})" for c in confusions],
        "",
        "![Confusion matrix](confusion_matrix.png)",
        "",
        "![Failure cases](failure_cases.png)",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Accuracy {overall['accuracy']:.3f} | macro F1 {overall['macro_f1']:.3f} "
          f"on {overall['n_images']} images")
    print("Weakest classes:")
    for r in sorted(rows, key=lambda r: r["f1"])[:3]:
        print(f"  {r['class']:<22} F1 {r['f1']:.3f}")
    print(f"Report written to {out / 'report.md'}")


if __name__ == "__main__":
    main()
