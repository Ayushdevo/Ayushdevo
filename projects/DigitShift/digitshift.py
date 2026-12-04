"""Train, stress-test, and run an 8x8 handwritten-digit classifier."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

OFFSETS = {"left": (0, -1), "right": (0, 1), "up": (-1, 0), "down": (1, 0)}

def shift(images, dy, dx):
    """Translate by at most one pixel, cropping at the border and filling with zero."""
    padded = np.pad(images, ((0, 0), (1, 1), (1, 1)))
    return padded[:, 1-dy:9-dy, 1-dx:9-dx]

def split():
    digits = load_digits()
    train, rest = train_test_split(np.arange(len(digits.target)), test_size=0.4,
                                   random_state=42, stratify=digits.target)
    dev, test = train_test_split(rest, test_size=0.5, random_state=42,
                                 stratify=digits.target[rest])
    return digits.images / 16, digits.target, train, dev, test

def fit(images, labels, augment=False):
    views = [images]
    if augment:
        views.extend(shift(images, *offset) for offset in OFFSETS.values())
    features = np.concatenate(views).reshape(-1, 64)
    return LogisticRegression(max_iter=1000).fit(features, np.tile(labels, len(views)))

def evaluate(model, images, labels):
    views = {"clean": images, **{k: shift(images, *v) for k,v in OFFSETS.items()}}
    counts = {name: int(np.sum(model.predict(view.reshape(-1,64)) == labels))
              for name, view in views.items()}
    return {"originals": len(labels), "correct": counts,
            "shift_accuracy": sum(counts[k] for k in OFFSETS)/(4*len(labels))}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["baseline", "evaluate", "predict"])
    parser.add_argument("--image", type=Path, help="JSON matrix of 8x8 intensities (0 to 16)")
    args = parser.parse_args()
    images, labels, train, dev, test = split()
    if args.command == "predict":
        if args.image is None:
            parser.error("predict requires --image")
        try:
            sample = np.asarray(json.loads(args.image.read_text()), dtype=float)
            if sample.shape != (8,8) or not np.isfinite(sample).all() or (sample < 0).any() or (sample > 16).any():
                raise ValueError("expected finite 8x8 intensities from 0 to 16")
        except (OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        model = fit(images[train], labels[train], augment=True)
        print(int(model.predict(sample.reshape(1,64)/16)[0]))
        return
    report = {}
    for name in (["baseline"] if args.command == "baseline" else ["baseline","augmented"]):
        model = fit(images[train], labels[train], augment=name=="augmented")
        subsets = {"dev": dev} if args.command == "baseline" else {"dev": dev, "test": test}
        report[name] = {key: evaluate(model, images[idx], labels[idx]) for key,idx in subsets.items()}
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
