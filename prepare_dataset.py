import os
import glob
import numpy as np


def normalize_frames_uniform(features: np.ndarray, target_frames: int = 30) -> np.ndarray:
   
    features = np.asarray(features, dtype=np.float32)

    if features.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {features.shape}")

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    current_frames, num_features = features.shape
    if current_frames == 0:
        return np.zeros((target_frames, num_features), dtype=np.float32)

    if current_frames == target_frames:
        return features

    indices = np.linspace(0, current_frames - 1, num=target_frames)
    indices = np.round(indices).astype(int)
    return features[indices]


def infer_label_from_rel_path(rel_npy_path: str) -> str:
   
    parent_dir = os.path.dirname(rel_npy_path)
    if not parent_dir or parent_dir == ".":
        return "unknown"
    return os.path.basename(parent_dir)


def main():
    input_root = "features_team1"
    output_dir = "processed_data"
    target_frames = 30

    if not os.path.exists(input_root):
        print(f"Error: '{input_root}' folder not found.")
        return

    npy_files = sorted(glob.glob(os.path.join(input_root, "**", "*.npy"), recursive=True))
    if not npy_files:
        print(f"No .npy files found inside '{input_root}'.")
        return

    X_list = []
    y_labels = []
    skipped_files = []

    print(f"Found {len(npy_files)} .npy files. Normalizing to ({target_frames}, F)...")

    for npy_path in npy_files:
        rel_path = os.path.relpath(npy_path, input_root)
        label = infer_label_from_rel_path(rel_path)

        try:
            arr = np.load(npy_path)
            norm_arr = normalize_frames_uniform(arr, target_frames=target_frames)

            if X_list and norm_arr.shape[1] != X_list[0].shape[1]:
                print(f"Skipping '{rel_path}': feature count mismatch {norm_arr.shape[1]} != {X_list[0].shape[1]}")
                skipped_files.append(rel_path)
                continue

            X_list.append(norm_arr)
            y_labels.append(label)
        except Exception as e:
            print(f"Failed on '{rel_path}': {e}")
            skipped_files.append(rel_path)

    if not X_list:
        print("No valid samples were processed.")
        return

    X = np.stack(X_list, axis=0).astype(np.float32)
    unique_labels = sorted(list(set(y_labels)))
    label_to_id = {name: idx for idx, name in enumerate(unique_labels)}
    y = np.array([label_to_id[lbl] for lbl in y_labels], dtype=np.int64)

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "X.npy"), X)
    np.save(os.path.join(output_dir, "y.npy"), y)
    np.save(os.path.join(output_dir, "label_names.npy"), np.array(unique_labels))

    print("\n--- Summary ---")
    print(f"Processed samples: {X.shape[0]}")
    print(f"Skipped files:     {len(skipped_files)}")
    print(f"X shape:           {X.shape}")
    print(f"y shape:           {y.shape}")
    print(f"Number of classes: {len(unique_labels)}")
    print(f"Classes:           {unique_labels}")
    print(f"Saved files to:    '{output_dir}/'")


if __name__ == "__main__":
    main()
    