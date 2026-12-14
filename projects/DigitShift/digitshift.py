"""Train, stress-test, and run an 8x8 handwritten-digit classifier."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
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

def confusion_by_view(model, images, labels):
    """Return one true-by-predicted confusion matrix per view."""
    digits = list(range(10))
    views = {"clean": images, **{name: shift(images, *offset) for name, offset in OFFSETS.items()}}
    return {
        "labels": digits, "originals": len(labels),
        "matrices": {
            name: confusion_matrix(labels, model.predict(image.reshape(-1, 64)), labels=digits).tolist()
            for name, image in views.items()
        },
    }


def correctness_by_view(model, images, labels):
    """Return paired booleans for each original across clean and shifted views."""
    flattened = images.reshape(-1, 64)
    clean = model.predict(flattened) == labels
    shifted = np.stack([
        model.predict(shift(images, *offset).reshape(-1, 64)) == labels
        for offset in OFFSETS.values()
    ])
    return clean, shifted


def paired_robustness(model, images, labels):
    """Count robustness per original, keeping its correlated views together."""
    clean, shifted = correctness_by_view(model, images, labels)
    return summarize_correctness(clean, shifted)


def summarize_correctness(clean, shifted):
    all_shifts = shifted.all(axis=0)
    return {
        "originals": len(clean),
        "clean_correct": int(clean.sum()),
        "all_shifts_correct": int(all_shifts.sum()),
        "clean_and_all_shifts_correct": int((clean & all_shifts).sum()),
        "clean_correct_lost_on_a_shift": int((clean & ~all_shifts).sum()),
    }


def by_digit(model, images, labels):
    """Break out the paired robustness counts by true digit."""
    clean, shifted = correctness_by_view(model, images, labels)
    return {str(digit): summarize_correctness(clean[labels == digit], shifted[:, labels == digit])
            for digit in np.unique(labels)}


def compare_robustness(baseline, augmented, images, labels):
    """Measure gains and regressions on exactly the same original samples."""
    base_clean, base_shift = correctness_by_view(baseline, images, labels)
    aug_clean, aug_shift = correctness_by_view(augmented, images, labels)
    base_all, aug_all = base_shift.all(axis=0), aug_shift.all(axis=0)
    return {
        "originals": len(labels),
        "all_shifts": {
            "gained": int((~base_all & aug_all).sum()),
            "lost": int((base_all & ~aug_all).sum()),
            "unchanged_correct": int((base_all & aug_all).sum()),
        },
        "centered": {
            "gained": int((~base_clean & aug_clean).sum()),
            "lost": int((base_clean & ~aug_clean).sum()),
            "unchanged_correct": int((base_clean & aug_clean).sum()),
        },
    }


def compare_intervals(baseline, augmented, images, labels):
    """Estimate paired accuracy changes, resampling originals within each digit."""
    base_clean, base_shift = correctness_by_view(baseline, images, labels)
    aug_clean, aug_shift = correctness_by_view(augmented, images, labels)
    names = ("centered", "mean_shifted", "all_shifts")
    deltas = np.column_stack((
        aug_clean.astype(float) - base_clean,
        aug_shift.mean(axis=0) - base_shift.mean(axis=0),
        aug_shift.all(axis=0).astype(float) - base_shift.all(axis=0),
    ))

    seed, resamples = 42, 2000
    rng = np.random.default_rng(seed)
    estimates = np.zeros((resamples, len(names)))
    for digit in np.unique(labels):
        group = deltas[labels == digit]
        draws = rng.integers(len(group), size=(resamples, len(group)))
        estimates += group[draws].sum(axis=1)
    estimates /= len(labels)
    bounds = np.percentile(estimates, [2.5, 97.5], axis=0)
    changes = {
        name: {
            "estimate": float(deltas[:, column].mean()),
            "lower_95": float(bounds[0, column]),
            "upper_95": float(bounds[1, column]),
        }
        for column, name in enumerate(names)
    }
    return {"originals": len(labels), "resamples": resamples, "seed": seed, "accuracy_change": changes}


def load_image(path):
    """Read an 8x8 array of JSON numbers in the model's raw intensity range."""
    with path.open("rb") as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError("image JSON must be at most 64 KiB")
    try:
        rows = json.loads(data.decode("utf-8-sig"))
    except (ValueError, RecursionError) as exc:
        raise ValueError("expected a UTF-8 JSON image") from exc
    if (
        not isinstance(rows, list) or len(rows) != 8
        or any(not isinstance(row, list) or len(row) != 8 for row in rows)
        or any(type(value) not in (int, float) or not 0 <= value <= 16
               for row in rows for value in row)
    ):
        raise ValueError("expected an 8x8 JSON array of numbers from 0 to 16")
    return np.asarray(rows, dtype=float)


def predict_views(model, image):
    """Report predictions for the supplied digit and its four translations."""
    images = np.asarray(image, dtype=float).reshape(1, 8, 8) / 16
    views = {"clean": images, **{key: shift(images, *offset) for key, offset in OFFSETS.items()}}
    predictions = model.predict(np.concatenate(list(views.values())).reshape(len(views), 64))
    return {key: int(value) for key, value in zip(views, predictions, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["baseline", "evaluate", "predict", "robustness", "by-digit", "compare", "confusion", "paired-intervals"])
    parser.add_argument("--image", type=Path, help="JSON matrix of 8x8 intensities (0 to 16)")
    parser.add_argument("--views", action="store_true", help="Show predictions across five views with predict")
    args = parser.parse_args()
    if args.views and args.command != "predict":
        parser.error("--views is only supported by predict")
    if args.image is not None and args.command != "predict":
        parser.error("--image is only supported by predict")
    if args.command == "predict":
        if args.image is None:
            parser.error("predict requires --image")
        try:
            sample = load_image(args.image)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        images, labels, train, _, _ = split()
        model = fit(images[train], labels[train], augment=True)
        if args.views:
            print(json.dumps(predict_views(model, sample), indent=2))
        else:
            print(int(model.predict(sample.reshape(1, 64) / 16)[0]))
        return
    images, labels, train, dev, test = split()
    if args.command in ("compare", "paired-intervals"):
        baseline = fit(images[train], labels[train])
        augmented = fit(images[train], labels[train], augment=True)
        compare = compare_intervals if args.command == "paired-intervals" else compare_robustness
        print(json.dumps({key: compare(baseline, augmented, images[idx], labels[idx])
                          for key, idx in {"dev": dev, "test": test}.items()}, indent=2))
        return
    report = {}
    for name in (["baseline"] if args.command == "baseline" else ["baseline","augmented"]):
        model = fit(images[train], labels[train], augment=name=="augmented")
        subsets = {"dev": dev} if args.command == "baseline" else {"dev": dev, "test": test}
        metric = {"robustness": paired_robustness, "by-digit": by_digit, "confusion": confusion_by_view}.get(args.command, evaluate)
        report[name] = {key: metric(model, images[idx], labels[idx]) for key, idx in subsets.items()}
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
