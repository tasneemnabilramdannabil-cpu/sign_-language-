import json
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

DATASET_DIR = Path(
    r"C:\Users\CLICK Laptop\.cache\kagglehub\datasets\risangbaskoro\wlasl-processed\versions\5"
)
VIDEOS_DIR = DATASET_DIR / "videos"
OUT_DIR = Path(
    r"C:\Users\CLICK Laptop\OneDrive\Desktop\project36\wlasl_ready_data"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FRAMES = 30
FEATURE_DIM = 258 
mp_holistic = mp.solutions.holistic


def extract_frame_features(results) -> np.ndarray:
  if results.pose_landmarks:
    pose = np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark],
        dtype=np.float32,
    ).flatten()
  else:
    pose = np.zeros(33 * 4, dtype=np.float32)

  if results.left_hand_landmarks:
    lh = np.array(
        [[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark],
        dtype=np.float32,
    ).flatten()
  else:
    lh = np.zeros(21 * 3, dtype=np.float32)

  if results.right_hand_landmarks:
    rh = np.array(
        [[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark],
        dtype=np.float32,
    ).flatten()
  else:
    rh = np.zeros(21 * 3, dtype=np.float32)

  return np.concatenate([pose, lh, rh])  # shape: (258,)


def align_to_30_frames(frames: list[np.ndarray]) -> np.ndarray:
  if len(frames) == 0:
    return np.zeros((TARGET_FRAMES, FEATURE_DIM), dtype=np.float32)
  arr = np.stack(frames, axis=0)  # (T, 258)
  indices = np.linspace(0, len(arr) - 1, TARGET_FRAMES)
  indices = np.round(indices).astype(int)
  return arr[indices]  # (30, 258)


def extract_video_sequence(video_path: Path, holistic) -> np.ndarray | None:
  cap = cv2.VideoCapture(str(video_path))
  if not cap.isOpened():
    return None

  seq = []
  while True:
    ret, frame = cap.read()
    if not ret:
      break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = holistic.process(rgb)
    seq.append(extract_frame_features(results))

  cap.release()
  return align_to_30_frames(seq)


def main():
  with open(DATASET_DIR / "nslt_100.json", "r", encoding="utf-8") as f:
    nslt = json.load(f)

  with open(
      DATASET_DIR / "wlasl_class_list.txt", "r", encoding="utf-8"
  ) as f:
    raw_classes = [line.strip().split("\t")[-1] for line in f if line.strip()]

  missing_ids = set()
  missing_path = DATASET_DIR / "missing.txt"
  if missing_path.exists():
    missing_ids = {
        line.strip()
        for line in missing_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

  
  samples_by_split = {"train": [], "val": [], "test": []}
  raw_label_set = set()

  for vid_id, info in nslt.items():
    if vid_id in missing_ids:
      continue
    video_file = VIDEOS_DIR / f"{vid_id}.mp4"
    if not video_file.exists():
      continue

    subset = info.get("subset", "")
    if subset not in samples_by_split:
      continue

    actions = info.get("action", [])
    if not actions:
      continue

    raw_lbl = int(actions[0])
    samples_by_split[subset].append((vid_id, video_file, raw_lbl))
    raw_label_set.add(raw_lbl)

  sorted_raw_labels = sorted(raw_label_set)
  label_to_idx = {raw_lbl: idx for idx, raw_lbl in enumerate(sorted_raw_labels)}
  label_names = np.array([
      raw_classes[r] if r < len(raw_classes) else str(r)
      for r in sorted_raw_labels
  ])

  splits_X = {}
  splits_y = {}

  with mp_holistic.Holistic(
      static_image_mode=False,
      model_complexity=1,
      min_detection_confidence=0.5,
      min_tracking_confidence=0.5,
  ) as holistic:
    for split_name, items in samples_by_split.items():
      X_list, y_list = [], []
      total = len(items)
      print(f"\nProcessing {split_name} ({total} videos)...")
      for i, (vid_id, vpath, raw_lbl) in enumerate(items, start=1):
        feat = extract_video_sequence(vpath, holistic)
        if feat is not None:
          X_list.append(feat)
          y_list.append(label_to_idx[raw_lbl])
        if i % 50 == 0 or i == total:
          print(f"  [{split_name}] {i}/{total} done")

      splits_X[split_name] = np.array(X_list, dtype=np.float32)
      splits_y[split_name] = np.array(y_list, dtype=np.int64)

  
  X_train = splits_X["train"]
  norm_mean = X_train.mean(axis=(0, 1), keepdims=False).astype(np.float32)
  norm_std = X_train.std(axis=(0, 1), keepdims=False).astype(np.float32)
  norm_std = np.where(norm_std < 1e-6, 1.0, norm_std)

  np.save(OUT_DIR / "X_train.npy", splits_X["train"])
  np.save(OUT_DIR / "y_train.npy", splits_y["train"])
  np.save(OUT_DIR / "X_val.npy", splits_X["val"])
  np.save(OUT_DIR / "y_val.npy", splits_y["val"])
  np.save(OUT_DIR / "X_test.npy", splits_X["test"])
  np.save(OUT_DIR / "y_test.npy", splits_y["test"])
  np.save(OUT_DIR / "label_names.npy", label_names)
  np.save(OUT_DIR / "norm_mean.npy", norm_mean)
  np.save(OUT_DIR / "norm_std.npy", norm_std)

  print("\nSaved all files to:", OUT_DIR)
  print("X_train shape:", splits_X["train"].shape)
  print("X_val shape:", splits_X["val"].shape)
  print("X_test shape:", splits_X["test"].shape)
  print("Num classes:", len(label_names))


if __name__ == "__main__":
  main()
