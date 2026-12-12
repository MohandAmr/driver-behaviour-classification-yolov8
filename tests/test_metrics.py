import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_behaviour.metrics import (  # noqa: E402
    confusion, per_class_report, plot_confusion_matrix, summary, top_confusions,
)

NAMES = ["safe_driving", "texting", "drowsy"]
Y_TRUE = [0, 0, 0, 1, 1, 1, 2, 2]
Y_PRED = [0, 0, 1, 1, 1, 0, 2, 0]


def test_per_class_report():
    rows = {r["class"]: r for r in per_class_report(Y_TRUE, Y_PRED, NAMES)}
    assert rows["drowsy"]["precision"] == 1.0
    assert rows["drowsy"]["recall"] == 0.5
    assert rows["safe_driving"]["support"] == 3


def test_summary():
    s = summary(Y_TRUE, Y_PRED, NAMES)
    assert s["accuracy"] == 5 / 8
    assert s["n_images"] == 8


def test_top_confusions():
    cm = confusion(Y_TRUE, Y_PRED, 3)
    assert cm.sum() == 8
    top = top_confusions(cm, NAMES, k=10)
    assert {(t["true"], t["pred"]) for t in top} == {
        ("safe_driving", "texting"), ("texting", "safe_driving"), ("drowsy", "safe_driving")}
    assert all(t["count"] == 1 for t in top)


def test_plot_confusion_matrix(tmp_path):
    path = tmp_path / "cm.png"
    plot_confusion_matrix(np.array([[2, 1], [0, 3]]), ["a", "b"], path)
    assert path.stat().st_size > 0
