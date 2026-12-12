"""Evaluation helpers: per-class metrics, confusion matrix and failure cases."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def per_class_report(y_true, y_pred, class_names: list[str]) -> list[dict]:
    labels = list(range(len(class_names)))
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return [
        {"class": name, "precision": float(p[i]), "recall": float(r[i]),
         "f1": float(f1[i]), "support": int(support[i])}
        for i, name in enumerate(class_names)
    ]


def summary(y_true, y_pred, class_names: list[str]) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows = per_class_report(y_true, y_pred, class_names)
    present = [r for r in rows if r["support"] > 0]
    return {
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "macro_f1": float(np.mean([r["f1"] for r in present])) if present else 0.0,
        "n_images": int(len(y_true)),
    }


def confusion(y_true, y_pred, n_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))


def top_confusions(cm: np.ndarray, class_names: list[str], k: int = 5) -> list[dict]:
    """The k most frequent (true -> predicted) mistakes."""
    errors = []
    for i in range(cm.shape[0]):
        row_total = cm[i].sum()
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                errors.append({
                    "true": class_names[i], "pred": class_names[j], "count": int(cm[i, j]),
                    "share_of_true": float(cm[i, j] / row_total) if row_total else 0.0,
                })
    errors.sort(key=lambda e: e["count"], reverse=True)
    return errors[:k]


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], path: str | Path,
                          normalize: bool = True) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = cm.astype(float)
    if normalize:
        sums = data.sum(axis=1, keepdims=True)
        data = np.divide(data, sums, out=np.zeros_like(data), where=sums > 0)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix" + (" (row-normalised)" if normalize else ""))
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if data[i, j] > 0:
                txt = f"{data[i, j]:.2f}" if normalize else str(int(data[i, j]))
                ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                        color="white" if data[i, j] > 0.5 * data.max() else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_failure_grid(failures: list[dict], path: str | Path, max_images: int = 16) -> None:
    """Grid of the most confident wrong predictions.
    Each failure is {"path", "true", "pred", "conf"}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    failures = sorted(failures, key=lambda f: f["conf"], reverse=True)[:max_images]
    if not failures:
        return
    cols = 4
    rows = (len(failures) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, f in zip(axes, failures):
        ax.imshow(Image.open(f["path"]).convert("RGB"))
        ax.set_title(f"true: {f['true']}\npred: {f['pred']} ({f['conf']:.2f})", fontsize=8)
    fig.suptitle("Most confident mistakes")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
