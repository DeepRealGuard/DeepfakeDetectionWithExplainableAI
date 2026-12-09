import os
import pandas as pd
from sklearn.model_selection import train_test_split

real_folder = r"D:\DeepRealGuard\face++dataset\ffpp_real"
fake_folder = r"D:\DeepRealGuard\face++dataset\ffpp_fake"

fake_files = [
    f for f in os.listdir(fake_folder)
    if f.lower().endswith(".mp4")
]

groups = {}

for filename in fake_files:
    name = os.path.splitext(filename)[0]
    ids = name.split("_")

    if len(ids) != 2:
        continue

    pair = tuple(sorted(ids))
    group_id = "_".join(pair)

    groups[group_id] = pair

group_ids = sorted(groups.keys())

# 70% training, 30% remaining
train_groups, remaining_groups = train_test_split(
    group_ids,
    test_size=0.30,
    random_state=42
)

# Divide remaining groups equally
val_groups, test_groups = train_test_split(
    remaining_groups,
    test_size=0.50,
    random_state=42
)

split_groups = {
    "train": train_groups,
    "validation": val_groups,
    "test": test_groups
}

rows = []

for split_name, selected_groups in split_groups.items():

    for group_id in selected_groups:

        id1, id2 = groups[group_id]

        # Real videos
        for video_id in [id1, id2]:
            filename = video_id + ".mp4"

            rows.append({
                "filename": filename,
                "path": os.path.join(real_folder, filename),
                "label": 0,
                "group_id": group_id,
                "split": split_name
            })

        # Fake videos
        for fake_id in [
            id1 + "_" + id2,
            id2 + "_" + id1
        ]:
            filename = fake_id + ".mp4"

            rows.append({
                "filename": filename,
                "path": os.path.join(fake_folder, filename),
                "label": 1,
                "group_id": group_id,
                "split": split_name
            })

df = pd.DataFrame(rows)

output_path = r"D:\DeepRealGuard\dataset_split.csv"
df.to_csv(output_path, index=False)

print("DATASET SPLIT COMPLETED")
print("-----------------------")
print("Total videos:", len(df))
print("\nSplit distribution:")
print(pd.crosstab(df["split"], df["label"]))

print("\nGroup distribution:")
print(df.groupby("split")["group_id"].nunique())

print("\nCSV saved at:", output_path)