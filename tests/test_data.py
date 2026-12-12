import csv
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_behaviour.classes import CLASSES  # noqa: E402
from driver_behaviour.data import (  # noqa: E402
    SPLITS, class_counts, collect_samples, load_config, split_samples, write_layout,
)


def _touch(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8fake")


@pytest.fixture
def raw(tmp_path):
    # Grouped source: 10 drivers x 2 classes x 5 images, with a CSV of drivers.
    rows = []
    for d in range(10):
        for folder in ("c0", "c1"):
            for k in range(5):
                name = f"img_{d}_{folder}_{k}.jpg"
                _touch(tmp_path / "sf" / folder / name)
                rows.append({"subject": f"p{d:03}", "classname": folder, "img": name})
    with open(tmp_path / "drivers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "classname", "img"])
        w.writeheader()
        w.writerows(rows)
    # Ungrouped source: 40 drowsy images.
    for k in range(40):
        _touch(tmp_path / "drowsy_src" / "closed" / f"d{k}.png")
    (tmp_path / "drowsy_src" / "closed" / "notes.txt").write_text("ignore me")

    cfg = {
        "classes": ["safe_driving", "texting", "drowsy"],
        "sources": [
            {"name": "sf", "root": "sf", "groups_csv": "drivers.csv",
             "map": {"c0": "safe_driving", "c1": "texting"}},
            {"name": "dd", "root": "drowsy_src", "map": {"closed": "drowsy"}},
        ],
    }
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(cfg))
    return tmp_path


def test_ten_unique_classes():
    assert len(CLASSES) == 10 == len(set(CLASSES))


def test_collect_reads_images_only(raw):
    samples = collect_samples(load_config(raw / "data.yaml"), raw)
    assert len(samples) == 100 + 40
    assert all(s.path.suffix in {".jpg", ".png"} for s in samples)
    assert {s.group for s in samples if s.label == "drowsy"} == {None}
    assert len({s.group for s in samples if s.group}) == 10


def test_unknown_class_rejected(tmp_path):
    bad = {"classes": ["a"], "sources": [{"name": "x", "root": ".", "map": {"f": "b"}}]}
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError):
        load_config(tmp_path / "bad.yaml")


def test_split_has_no_driver_leakage(raw):
    samples = collect_samples(load_config(raw / "data.yaml"), raw)
    splits = split_samples(samples, seed=0)
    groups = {split: {s.group for s in splits[split] if s.group} for split in SPLITS}
    assert not groups["train"] & groups["val"]
    assert not groups["train"] & groups["test"]
    assert not groups["val"] & groups["test"]
    assert sum(len(v) for v in splits.values()) == len(samples)


def test_split_is_reproducible(raw):
    samples = collect_samples(load_config(raw / "data.yaml"), raw)
    a = split_samples(samples, seed=7)
    b = split_samples(samples, seed=7)
    assert all([s.path for s in a[k]] == [s.path for s in b[k]] for k in SPLITS)


def test_ungrouped_split_is_stratified(raw):
    samples = collect_samples(load_config(raw / "data.yaml"), raw)
    counts = class_counts(split_samples(samples, seed=0), ["drowsy"])
    assert counts["train"]["drowsy"] == 28
    assert counts["val"]["drowsy"] == 6
    assert counts["test"]["drowsy"] == 6


def test_write_layout(raw, tmp_path):
    cfg = load_config(raw / "data.yaml")
    splits = split_samples(collect_samples(cfg, raw), seed=0)
    out = tmp_path / "processed"
    write_layout(splits, out, cfg["classes"])
    for split in SPLITS:
        for cls in cfg["classes"]:
            assert (out / split / cls).is_dir()
    n_files = sum(1 for p in out.rglob("*") if p.is_file())
    assert n_files == 140
