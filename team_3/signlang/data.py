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


def load_dataset(root, seq_len):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    labels, samples, targets = [], [], []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(class_dir.glob("*.npy"))
        if not files:
            continue
        index = len(labels)
        labels.append(class_dir.name)
        for file in files:
            samples.append(resample(np.load(file), seq_len))
            targets.append(index)

    if len(labels) < 2:
        raise ValueError(f"Need at least 2 classes with .npy files under {root}, found {len(labels)}")
    feature_sizes = {s.shape[1] for s in samples}
    if len(feature_sizes) > 1:
        raise ValueError(f"Inconsistent feature sizes across samples: {sorted(feature_sizes)}")

    return np.stack(samples), np.array(targets, dtype=np.int64), labels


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
