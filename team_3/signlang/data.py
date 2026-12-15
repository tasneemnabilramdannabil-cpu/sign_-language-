import csv
from pathlib import Path

import numpy as np


def resample(sequence, length):
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 2:
        raise ValueError(f"Expected a (frames, features) array, got shape {sequence.shape}")
    if len(sequence) == 0:
        return np.zeros((length, sequence.shape[1]), dtype=np.float32)
    # Same uniform sampling as Team 2's prepare_dataset.py, so the whole sign is kept.
    return sequence[np.round(np.linspace(0, len(sequence) - 1, length)).astype(int)]


def hand_features(samples):
    """Keep only hand shape: each hand relative to its wrist, so seating position is not visible to the model."""
    if samples.shape[-1] != 258:
        raise ValueError(f"Hands-only mode needs 258 features per frame, got {samples.shape[-1]}")
    hands = samples[..., 132:].reshape(*samples.shape[:-1], 2, 21, 3)
    return (hands - hands[..., :1, :]).reshape(*samples.shape[:-1], 126)


def body_features(samples):
    """Upper body and hands measured from the shoulders in shoulder widths, so camera distance and framing do not matter.

    Expects isotropic keypoints (x and z scaled by width/height, see extract_keypoints.make_isotropic).
    """
    if samples.shape[-1] != 258:
        raise ValueError(f"Body mode needs 258 features per frame, got {samples.shape[-1]}")
    pose = samples[..., :132].reshape(*samples.shape[:-1], 33, 4)[..., :25, :3]  # head to hips; legs are often off camera
    hands = samples[..., 132:].reshape(*samples.shape[:-1], 42, 3)
    points = np.concatenate([pose, hands], axis=-2)
    centre = (pose[..., 11, :] + pose[..., 12, :]) / 2
    width = np.linalg.norm(pose[..., 11, :2] - pose[..., 12, :2], axis=-1)
    seen = (width > 1e-3)[..., None, None] & (points != 0).any(axis=-1, keepdims=True)
    out = (points - centre[..., None, :]) / np.maximum(width, 1e-3)[..., None, None]
    return np.where(seen, out, 0).astype(np.float32).reshape(*samples.shape[:-1], 67 * 3)


FEATURES = {"all": lambda samples: samples, "hands": hand_features, "body": body_features}


def load_dataset(root, seq_len, with_files=False):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    labels, samples, targets, paths = [], [], [], []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(class_dir.glob("*.npy"))
        if not files:
            continue
        index = len(labels)
        labels.append(class_dir.name)
        for file in files:
            samples.append(resample(np.load(file), seq_len))
            targets.append(index)
            paths.append(file)

    if len(labels) < 2:
        raise ValueError(f"Need at least 2 classes with .npy files under {root}, found {len(labels)}")
    feature_sizes = {s.shape[1] for s in samples}
    if len(feature_sizes) > 1:
        raise ValueError(f"Inconsistent feature sizes across samples: {sorted(feature_sizes)}")

    dataset = np.stack(samples), np.array(targets, dtype=np.int64), labels
    return (*dataset, paths) if with_files else dataset


def split_from_csv(files, csv_path):
    """Train/val/test indices from a CSV with Filename and Split columns (e.g. the dataset's signer-based split)."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        split_of = {Path(row["Filename"]).stem: row["Split"].strip().lower() for row in csv.DictReader(f)}
    parts = {"train": [], "val": [], "test": []}
    for i, file in enumerate(files):
        split = split_of.get(Path(file).stem)
        if split not in parts:
            raise ValueError(f"{file} has no train/val/test split in {csv_path} (got {split!r})")
        parts[split].append(i)
    if not all(parts.values()):
        raise ValueError(f"Empty split in {csv_path}: " + ", ".join(f"{k}={len(v)}" for k, v in parts.items()))
    return tuple(np.array(parts[k]) for k in ("train", "val", "test"))


def stratified_split(targets, val_fraction, test_fraction, rng):
    train, val, test = [], [], []
    for cls in np.unique(targets):
        indices = rng.permutation(np.flatnonzero(targets == cls))
        if len(indices) < 3:
            raise ValueError(f"Class {cls} has {len(indices)} samples, at least 3 are required")
        n_test = max(1, round(len(indices) * test_fraction))
        n_val = max(1, round(len(indices) * val_fraction))
        test.extend(indices[:n_test])
        val.extend(indices[n_test:n_test + n_val])
        train.extend(indices[n_test + n_val:])
    return np.array(train), np.array(val), np.array(test)


class Normalizer:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def fit(cls, samples):
        return cls(samples.mean(axis=(0, 1)), samples.std(axis=(0, 1)) + 1e-6)

    def __call__(self, samples):
        return (samples - self.mean) / self.std
