
import numpy as np
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent

FEATURE_FILE = BASE_PATH / "features" / "face_video_features.npz"

OUTPUT_DIR = BASE_PATH / "features"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load extracted face features
data = np.load(FEATURE_FILE)

X = data["X"]
y = data["y"]
filenames = data["filenames"]
splits = data["splits"]

print("Total extracted videos:", len(X))
print("Feature matrix shape:", X.shape)

# Prepare train, validation and test datasets
for split_name in ["train", "validation", "test"]:

    indices = np.where(splits == split_name)[0]

    X_split = X[indices]
    y_split = y[indices]
    filenames_split = filenames[indices]

    output_file = OUTPUT_DIR / f"face_{split_name}_data.npz"

    np.savez_compressed(
        output_file,
        X=X_split,
        y=y_split,
        filenames=filenames_split
    )

    real_count = np.sum(y_split == 0)
    fake_count = np.sum(y_split == 1)

    print("\n", split_name.upper(), "DATA")
    print("----------------------")
    print("Videos:", len(X_split))
    print("Features:", X_split.shape)
    print("Real:", real_count)
    print("Fake:", fake_count)
    print("Saved:", output_file)

print("\nFACE TRAINING DATA PREPARATION COMPLETED")
