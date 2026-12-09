
import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog, local_binary_pattern
from pathlib import Path

# Dataset paths
REAL_PATH = Path("face++dataset/ffpp_real")
FAKE_PATH = Path("face++dataset/ffpp_fake")

# Feature settings
IMAGE_SIZE = (128, 128)
NUM_SAMPLES = 5

def extract_features(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    # Select the middle frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)

    success, frame = cap.read()
    cap.release()

    if not success:
        return None

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize frame
    gray = cv2.resize(gray, IMAGE_SIZE)

    # HOG feature extraction
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True
    )

    # LBP feature extraction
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

    # Combine HOG and LBP
    combined_features = np.concatenate(
        [hog_features, lbp_hist]
    )

    return combined_features


# Test on 5 real and 5 fake videos
sample_videos = []

sample_videos.extend(
    [(path, 0) for path in sorted(REAL_PATH.glob("*.mp4"))[:NUM_SAMPLES]]
)

sample_videos.extend(
    [(path, 1) for path in sorted(FAKE_PATH.glob("*.mp4"))[:NUM_SAMPLES]]
)

features_list = []

for video_path, label in sample_videos:

    features = extract_features(video_path)

    if features is not None:
        features_list.append(features)
        print("Successfully extracted:", video_path.name)
    else:
        print("Failed:", video_path.name)

print("\nFEATURE EXTRACTION TEST")
print("-----------------------")
print("Videos processed:", len(features_list))

if features_list:
    print("Number of features per video:", len(features_list[0]))
