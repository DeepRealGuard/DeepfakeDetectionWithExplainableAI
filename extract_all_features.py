
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from pathlib import Path

# Project paths
BASE_PATH = Path(__file__).resolve().parent

REAL_PATH = BASE_PATH / "face++dataset" / "ffpp_real"
FAKE_PATH = BASE_PATH / "face++dataset" / "ffpp_fake"

OUTPUT_PATH = BASE_PATH / "features"
OUTPUT_PATH.mkdir(exist_ok=True)

IMAGE_SIZE = (128, 128)


def extract_features(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)

    success, frame = cap.read()
    cap.release()

    if not success:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMAGE_SIZE)

    # HOG features
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    # LBP features
    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(11),
        range=(0, 10)
    )

    lbp_hist = lbp_hist.astype("float32")
    lbp_hist /= (lbp_hist.sum() + 1e-7)

    return np.concatenate([hog_features, lbp_hist])


# Collect video paths and labels
video_files = []

video_files.extend(
    [(path, 0) for path in sorted(REAL_PATH.glob("*.mp4"))]
)

video_files.extend(
    [(path, 1) for path in sorted(FAKE_PATH.glob("*.mp4"))]
)

print("TOTAL VIDEOS:", len(video_files))
print("Starting feature extraction...\n")

features = []
labels = []
filenames = []

failed = 0

for index, (video_path, label) in enumerate(video_files, start=1):

    feature_vector = extract_features(video_path)

    if feature_vector is not None:
        features.append(feature_vector)
        labels.append(label)
        filenames.append(video_path.name)
    else:
        failed += 1
        print("Failed:", video_path.name)

    if index % 50 == 0 or index == len(video_files):
        print(
            f"Processed: {index}/{len(video_files)} | "
            f"Successful: {len(features)} | Failed: {failed}"
        )


# Convert to NumPy arrays
X = np.array(features, dtype=np.float32)
y = np.array(labels, dtype=np.int32)
filenames = np.array(filenames)

# Save extracted features
np.savez_compressed(
    OUTPUT_PATH / "video_features.npz",
    X=X,
    y=y,
    filenames=filenames
)

print("\nFEATURE EXTRACTION COMPLETED")
print("----------------------------")
print("Successful videos:", len(features))
print("Failed videos:", failed)
print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)
print("Saved at:", OUTPUT_PATH / "video_features.npz")
