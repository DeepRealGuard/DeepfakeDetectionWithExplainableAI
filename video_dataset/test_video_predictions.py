
import cv2
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from skimage.feature import hog, local_binary_pattern

print("LOADING TUNED MODEL")
print("-------------------")

model = joblib.load("models/tuned_face_svm_model.pkl")
scaler = joblib.load("models/tuned_face_svm_scaler.pkl")

cascade = cv2.CascadeClassifier(
    "cascades/haarcascade_frontalface_default.xml"
)

REAL_DIR = Path("face++dataset/ffpp_real")
FAKE_DIR = Path("face++dataset/ffpp_fake")

split_data = pd.read_csv("dataset_split.csv")
test_data = split_data[split_data["split"] == "test"].copy()

print("Test videos:", len(test_data))


def extract_features(video_path):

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

        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        if len(faces) == 0:
            continue

        x, y, w, h = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        face_crop = frame[y:y+h, x:x+w]

        face_crop = cv2.resize(
            face_crop,
            (128, 128)
        )

        face_gray = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2GRAY
        )

        hog_features = hog(
            face_gray,
            orientations=9,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        lbp = local_binary_pattern(
            face_gray,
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

        features = np.concatenate(
            (hog_features, lbp_hist)
        )

        frame_features.append(features)

    cap.release()

    if len(frame_features) == 0:
        return None

    video_features = np.mean(frame_features, axis=0)

    return video_features



results = []

print("\nTESTING VIDEOS")
print("--------------")

for index, row in test_data.iterrows():

    filename = row["filename"]
    actual_label = int(row["label"])

    if actual_label == 0:
        video_path = REAL_DIR / filename
    else:
        video_path = FAKE_DIR / filename

    feature_vector = extract_features(video_path)

    if feature_vector is None:
        print("SKIPPED:", filename, "- No face/features")
        results.append({
            "filename": filename,
            "actual": actual_label,
            "predicted": None,
            "result": "SKIPPED"
        })
        continue

    feature_vector = feature_vector.reshape(1, -1)

    scaled_features = scaler.transform(feature_vector)

    prediction = int(model.predict(scaled_features)[0])

    status = "CORRECT" if prediction == actual_label else "WRONG"

    print(filename, "|", status)

    results.append({
        "filename": filename,
        "actual": actual_label,
        "predicted": prediction,
        "result": status
    })


results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/tuned_video_predictions.csv",
    index=False
)

valid_results = results_df[
    results_df["predicted"].notna()
]

correct = (
    valid_results["actual"] ==
    valid_results["predicted"]
).sum()

tested = len(valid_results)
skipped = len(results_df) - tested

print("\nFINAL SUMMARY")
print("-------------")
print("Total test videos:", len(test_data))
print("Successfully tested:", tested)
print("Skipped videos:", skipped)
print("Correct predictions:", correct)

if tested > 0:
    accuracy = correct / tested * 100
    print(f"Prediction accuracy: {accuracy:.2f}%")

print("\nResults saved to outputs/tuned_video_predictions.csv")
