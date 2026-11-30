import numpy as np
import os

file_path = "output/test_features.npy"

if not os.path.exists(file_path):
    print("Error: NPY file not found!")
else:

    data = np.load(file_path)

    print("Data loaded successfully!")

    print("-------------------------")
    print("Number of frames:", data.shape[0])
    print("Features per frame:", data.shape[1])
    print("Data shape:", data.shape)
    print("Data type:", data.dtype)
    print("-------------------------")

    if data.ndim == 2 and data.shape[1] == 258:
        print("SUCCESS: Data is ready!")
    else:
        print("ERROR: Incorrect data shape!")