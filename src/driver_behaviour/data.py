"""Dataset pipeline: collect images from one or more raw datasets, map their
folders onto the 10 target classes, split without leakage and write the
folder layout YOLOv8 classification expects:

    <out>/train/<class>/*.jpg
    <out>/val/<class>/*.jpg
    <out>/test/<class>/*.jpg
"""

from __future__ import annotations

import csv
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    # Samples that share a group (the same driver) always land in the same
    # split, so the model is never tested on a person it was trained on.
    group: str | None = None


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "classes" not in cfg or "sources" not in cfg:
        raise ValueError(f"{path}: config needs 'classes' and 'sources'")
    for src in cfg["sources"]:
        unknown = set(src["map"].values()) - set(cfg["classes"])
        if unknown:
            raise ValueError(f"source {src.get('name')}: unknown classes {sorted(unknown)}")
    return cfg


def _read_groups(csv_path: Path, img_col: str, group_col: str) -> dict[str, str]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {row[img_col]: row[group_col] for row in csv.DictReader(f)}


def collect_samples(cfg: dict, base_dir: str | Path = ".") -> list[Sample]:
    """Walk every source in the config and return labelled samples."""
    base_dir = Path(base_dir)
    samples: list[Sample] = []
    for src in cfg["sources"]:
        name = src.get("name", "source")
        root = base_dir / src["root"]
        if not root.is_dir():
            raise FileNotFoundError(f"source '{name}': folder not found: {root}")
        groups = None
        if src.get("groups_csv"):
            groups = _read_groups(
                base_dir / src["groups_csv"],
                src.get("img_column", "img"),
                src.get("group_column", "subject"),
            )
        for folder, label in src["map"].items():
            folder_path = root / folder
            if not folder_path.is_dir():
                raise FileNotFoundError(f"source '{name}': class folder not found: {folder_path}")
            for p in sorted(folder_path.rglob("*")):
                if p.suffix.lower() not in IMG_EXTS:
                    continue
                group = None
                if groups is not None:
                    subject = groups.get(p.name)
                    group = f"{name}:{subject}" if subject else None
                samples.append(Sample(p, label, group))
    return samples


def _stratified_split(samples, ratios, rng):
    out = {s: [] for s in SPLITS}
    by_class = defaultdict(list)
    for s in samples:
        by_class[s.label].append(s)
    for label in sorted(by_class):
        items = by_class[label]
        rng.shuffle(items)
        n = len(items)
        n_train = round(n * ratios[0])
        n_val = round(n * ratios[1])
        out["train"] += items[:n_train]
        out["val"] += items[n_train:n_train + n_val]
        out["test"] += items[n_train + n_val:]
    return out


def _group_split(samples, ratios, rng):
    """Assign whole groups to splits, always filling the split that is
    furthest below its target share of images."""
    out = {s: [] for s in SPLITS}
    by_group = defaultdict(list)
    for s in samples:
        by_group[s.group].append(s)
    groups = sorted(by_group)
    rng.shuffle(groups)
    total = len(samples)
    for g in groups:
        deficit = [ratios[i] * total - len(out[split]) for i, split in enumerate(SPLITS)]
        split = SPLITS[max(range(3), key=lambda i: deficit[i])]
        out[split] += by_group[g]
    return out


def split_samples(samples: list[Sample], ratios=(0.7, 0.15, 0.15), seed: int = 42):
    """Split into train/val/test. Samples with a group are split by group
    (no driver appears in two splits); the rest are split per class."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    rng = random.Random(seed)
    grouped = [s for s in samples if s.group is not None]
    ungrouped = [s for s in samples if s.group is None]
    out = {s: [] for s in SPLITS}
    for part in (_group_split(grouped, ratios, rng), _stratified_split(ungrouped, ratios, rng)):
        for split in SPLITS:
            out[split] += part[split]
    return out


def class_counts(splits: dict[str, list[Sample]], classes: list[str]) -> dict[str, dict[str, int]]:
    counts = {}
    for split, items in splits.items():
        c = Counter(s.label for s in items)
        counts[split] = {cls: c.get(cls, 0) for cls in classes}
    return counts


def write_layout(splits: dict[str, list[Sample]], out_dir: str | Path, classes: list[str],
                 mode: str = "copy") -> None:
    """Write the YOLOv8 classification folder layout. mode is 'copy' or 'link'
    (hard links save disk space when source and output share a drive)."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split, items in splits.items():
        for cls in classes:
            (out_dir / split / cls).mkdir(parents=True, exist_ok=True)
        used = set()
        for s in items:
            # Prefix with the parent folder so files from different sources never collide.
            name = f"{s.path.parent.name}_{s.path.name}"
            stem, ext = os.path.splitext(name)
            i = 1
            while (s.label, name) in used:
                name = f"{stem}_{i}{ext}"
                i += 1
            used.add((s.label, name))
            dst = out_dir / split / s.label / name
            if mode == "link":
                try:
                    os.link(s.path, dst)
                    continue
                except OSError:
                    pass
            shutil.copy2(s.path, dst)
