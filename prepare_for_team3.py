import os
import numpy as np


def stratified_split_indices(y: np.ndarray, test_ratio: float = 0.15, val_ratio: float = 0.15, seed: int = 42):
    
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    unique_classes = np.unique(y)
    for cls in unique_classes:
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        n = len(cls_indices)

        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))

       
        if n - (n_test + n_val) < 1:
            if n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1

        test_idx.extend(cls_indices[:n_test])
        val_idx.extend(cls_indices[n_test : n_test + n_val])
        train_idx.extend(cls_indices[n_test + n_val :])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return np.array(train_idx, dtype=np.int64), np.array(val_idx, dtype=np.int64), np.array(test_idx, dtype=np.int64)


def augment_sample(sample: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    
    T, F = sample.shape
    aug = sample.copy()

    
    shift = int(rng.integers(-2, 3))
    if shift > 0:
        aug = np.concatenate([np.repeat(aug[:1], shift, axis=0), aug[:-shift]], axis=0)
    elif shift < 0:
        s = abs(shift)
        aug = np.concatenate([aug[s:], np.repeat(aug[-1:], s, axis=0)], axis=0)

    
    noise = rng.normal(loc=0.0, scale=0.015, size=(T, F)).astype(np.float32)
    aug = aug + noise
    return aug.astype(np.float32)


def main():
    input_dir = "processed_data"
    output_dir = "team3_ready_data"

    X_path = os.path.join(input_dir, "X.npy")
    y_path = os.path.join(input_dir, "y.npy")
    labels_path = os.path.join(input_dir, "label_names.npy")

    if not (os.path.exists(X_path) and os.path.exists(y_path)):
        print("Error: 'processed_data/X.npy' or 'processed_data/y.npy' not found.")
        return

    X = np.load(X_path).astype(np.float32)
    y = np.load(y_path).astype(np.int64)
    label_names = np.load(labels_path, allow_pickle=True) if os.path.exists(labels_path) else None

    train_idx, val_idx, test_idx = stratified_split_indices(y, test_ratio=0.15, val_ratio=0.15, seed=42)

    X_train_raw, y_train_raw = X[train_idx], y[train_idx]
    X_val_raw, y_val = X[val_idx], y[val_idx]
    X_test_raw, y_test = X[test_idx], y[test_idx]

    rng = np.random.default_rng(42)
    aug_samples = [X_train_raw]
    aug_labels = [y_train_raw]

    for _ in range(2):
        aug_x = np.stack([augment_sample(s, rng) for s in X_train_raw], axis=0)
        aug_samples.append(aug_x)
        aug_labels.append(y_train_raw.copy())

    X_train_aug = np.concatenate(aug_samples, axis=0).astype(np.float32)
    y_train_aug = np.concatenate(aug_labels, axis=0).astype(np.int64)

    
    mean = X_train_aug.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = X_train_aug.std(axis=(0, 1), keepdims=True).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    X_train = ((X_train_aug - mean) / std).astype(np.float32)
    X_val = ((X_val_raw - mean) / std).astype(np.float32)
    X_test = ((X_test_raw - mean) / std).astype(np.float32)

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train_aug)
    np.save(os.path.join(output_dir, "X_val.npy"), X_val)
    np.save(os.path.join(output_dir, "y_val.npy"), y_val)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)
    np.save(os.path.join(output_dir, "norm_mean.npy"), mean)
    np.save(os.path.join(output_dir, "norm_std.npy"), std)
    if label_names is not None:
        np.save(os.path.join(output_dir, "label_names.npy"), label_names)

    print("--- Team 2 Final Dataset Summary ---")
    print(f"X_train: {X_train.shape} | y_train: {y_train_aug.shape}")
    print(f"X_val:   {X_val.shape}   | y_val:   {y_val.shape}")
    print(f"X_test:  {X_test.shape}  | y_test:  {y_test.shape}")
    print(f"Saved all ready files to: '{output_dir}/'")


if __name__ == "__main__":
    main()