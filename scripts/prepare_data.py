"""Build the train/val/test dataset from the raw sources in a config file.

    python scripts/prepare_data.py --config configs/data.yaml --out data/processed
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_behaviour.data import (  # noqa: E402
    SPLITS, class_counts, collect_samples, load_config, split_samples, write_layout,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15),
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=("copy", "link"), default="copy",
                    help="copy files, or hard-link them to save disk space")
    ap.add_argument("--allow-missing", action="store_true",
                    help="drop classes that have no images instead of stopping")
    args = ap.parse_args()

    cfg = load_config(args.config)
    classes = list(cfg["classes"])
    samples = collect_samples(cfg, base_dir=Path(args.config).resolve().parents[1])
    print(f"Collected {len(samples)} images from {len(cfg['sources'])} source(s)")

    present = {s.label for s in samples}
    missing = [c for c in classes if c not in present]
    if missing:
        if not args.allow_missing:
            sys.exit(f"No images for classes: {missing}. Add a source for them, "
                     "or pass --allow-missing to train without them.")
        print(f"WARNING: dropping classes with no images: {missing}")
        classes = [c for c in classes if c in present]

    splits = split_samples(samples, tuple(args.ratios), seed=args.seed)

    # Leakage check: no driver may appear in more than one split.
    seen = {}
    for split in SPLITS:
        for s in splits[split]:
            if s.group is not None and seen.setdefault(s.group, split) != split:
                sys.exit(f"Leakage: group {s.group} is in {seen[s.group]} and {split}")

    counts = class_counts(splits, classes)
    width = max(len(c) for c in classes)
    print(f"\n{'class':<{width}}  " + "  ".join(f"{s:>6}" for s in SPLITS))
    for c in classes:
        print(f"{c:<{width}}  " + "  ".join(f"{counts[s][c]:>6}" for s in SPLITS))
        for s in ("val", "test"):
            if counts[s][c] == 0:
                print(f"  WARNING: '{c}' has no {s} images")

    write_layout(splits, args.out, classes, mode=args.mode)
    print(f"\nDataset written to {args.out}")


if __name__ == "__main__":
    main()
