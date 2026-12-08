from pathlib import Path
import numpy as np

data_dir = Path(
    r"C:\Users\CLICK Laptop\OneDrive\Desktop\project36\wlasl_ready_data"
)

expected_files = [
    "X_train.npy",
    "y_train.npy",
    "X_val.npy",
    "y_val.npy",
    "X_test.npy",
    "y_test.npy",
    "label_names.npy",
    "norm_mean.npy",
    "norm_std.npy",
]

for fname in expected_files:
  p = data_dir / fname
  assert p.exists(), f"Missing file: {fname}"
  arr = np.load(p, allow_pickle=True)
  has_nan = np.isnan(arr).any() if np.issubdtype(arr.dtype, np.number) else False
  has_inf = np.isinf(arr).any() if np.issubdtype(arr.dtype, np.number) else False
  print(
      f"{fname:16s} | shape={str(arr.shape):16s} | dtype={str(arr.dtype):10s} |"
      f" nan={has_nan} | inf={has_inf}"
  )

assert np.load(data_dir / "X_train.npy").shape[1:] == (30, 258)
assert np.load(data_dir / "X_val.npy").shape[1:] == (30, 258)
assert np.load(data_dir / "X_test.npy").shape[1:] == (30, 258)
print("\nTeam 2 data verification passed!")