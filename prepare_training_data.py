
import numpy as np
import pandas as pd
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent

FEATURE_PATH = BASE_PATH / "features" / "video_features.npz"
SPLIT_PATH = BASE_PATH / "dataset_split.csv"
OUTPUT_PATH = BASE_PATH / "features"

# Load extracted features
data = np.load(FEATURE_PATH)

X = data["X"]
y = data["y"]
filenames = data["filenames"]

# Load existing dataset split
split_df = pd.read_csv(SPLIT_PATH)

# Create feature dataframe
feature_df = pd.DataFrame({
    "filename": filenames,
    "label": y.tolist()
})

# Connect features with their split information
merged_df = feature_df.merge(
    split_df[["filename", "label", "split", "group_id"]],
    on=["filename", "label"],
    how="inner"
)

# Verify all videos are matched
print("Total extracted videos:", len(feature_df))
print("Videos matched with split:", len(merged_df))

if len(merged_df) != len(feature_df):
    raise ValueError("Some videos could not be matched with dataset_split.csv")

# Preserve the original feature order
feature_lookup = {
    filename: index
    for index, filename in enumerate(filenames)
}

for split_name in ["train", "validation", "test"]:

    split_data = merged_df[merged_df["split"] == split_name]

    indices = [
        feature_lookup[filename]
        for filename in split_data["filename"]
    ]

    X_split = X[indices]
    y_split = y[indices]

    np.savez_compressed(
        OUTPUT_PATH / f"{split_name}_data.npz",
        X=X_split,
        y=y_split,
        filenames=split_data["filename"].to_numpy(),
        group_ids=split_data["group_id"].to_numpy()
    )

    print(f"\n{split_name.upper()} DATA")
    print("Videos:", len(X_split))
    print("Features:", X_split.shape)
    print("Real:", np.sum(y_split == 0))
    print("Fake:", np.sum(y_split == 1))

print("\nDATA PREPARATION COMPLETED")
