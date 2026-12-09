
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from skimage.feature import hog, local_binary_pattern


# Project paths
BASE_PATH = Path(__file__).resolve().parent

REAL_PATH = BASE_PATH / "face++dataset" / "ffpp_real"
FAKE_PATH = BASE_PATH / "face++dataset" / "ffpp_fake"

CASCADE_PATH = BASE_PATH / "cascades" / "haarcascade_frontalface_default.xml"

SPLIT_FILE = BASE_PATH / "dataset_split.csv"

OUTPUT_PATH = BASE_PATH / "features" / "face_video_features.npz"

# Load face detector
face_detector = cv2.CascadeClassifier(str(CASCADE_PATH))

if face_detector.empty():
    raise RuntimeError("Haar Cascade could not be loaded!")

print("Haar Cascade loaded successfully!")


# Extract HOG and LBP features
def extract_features(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = cv2.resize(gray, (128, 128))

    # HOG features
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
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
    lbp_hist = lbp_hist / (lbp_hist.sum() + 1e-7)

    return np.concatenate((hog_features, lbp_hist))


# Extract features from selected video frames
def process_video(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        return None

    frame_positions = [
        int(total_frames * 0.25),
        int(total_frames * 0.50),
        int(total_frames * 0.75)
    ]

    frame_features = []

    for position in frame_positions:

        cap.set(cv2.CAP_PROP_POS_FRAMES, position)

        success, frame = cap.read()

        if not success:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        if len(faces) == 0:
            continue

        # Select largest detected face
        x, y, w, h = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        face_crop = frame[y:y+h, x:x+w]

        face_crop = cv2.resize(face_crop, (128, 128))

        features = extract_features(face_crop)

        frame_features.append(features)

    cap.release()

    if len(frame_features) == 0:
        return None

    # Average features from successfully processed frames
    video_features = np.mean(frame_features, axis=0)

    return video_features


# Read existing group-based dataset split
split_df = pd.read_csv(SPLIT_FILE)

all_features = []
all_labels = []
all_filenames = []
all_splits = []
failed_videos = []

total_videos = len(split_df)

print("\nFACE FEATURE EXTRACTION STARTED")
print("--------------------------------")

for index, row in split_df.iterrows():

    filename = row["filename"]
    label = int(row["label"])
    split = row["split"]

    if label == 0:
        video_path = REAL_PATH / filename
    else:
        video_path = FAKE_PATH / filename

    features = process_video(video_path)

    if features is None:
        failed_videos.append(filename)
        continue

    all_features.append(features)
    all_labels.append(label)
    all_filenames.append(filename)
    all_splits.append(split)

    if (index + 1) % 100 == 0:
        print(
            f"Processed: {index + 1}/{total_videos} | "
            f"Successful: {len(all_features)} | "
            f"Failed: {len(failed_videos)}"
        )


# Save extracted features
all_features = np.array(all_features, dtype=np.float32)
all_labels = np.array(all_labels, dtype=np.int64)
all_filenames = np.array(all_filenames)
all_splits = np.array(all_splits)

np.savez_compressed(
    OUTPUT_PATH,
    X=all_features,
    y=all_labels,
    filenames=all_filenames,
    splits=all_splits
)

print("\nFACE FEATURE EXTRACTION COMPLETED")
print("---------------------------------")
print("Total videos:", total_videos)
print("Successful videos:", len(all_features))
print("Failed videos:", len(failed_videos))
print("Feature matrix shape:", all_features.shape)
print("Labels shape:", all_labels.shape)
print("Saved at:", OUTPUT_PATH)

if failed_videos:
    print("\nFailed video examples:")
    for filename in failed_videos[:20]:
        print(filename)
