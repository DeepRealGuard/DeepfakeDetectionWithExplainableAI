import sys
import cv2
import numpy as np
import joblib

from pathlib import Path
from skimage.feature import hog, local_binary_pattern


# Project paths
BASE_PATH = Path(__file__).resolve().parent

CASCADE_PATH = BASE_PATH / "cascades" / "haarcascade_frontalface_default.xml"

MODEL_PATH = BASE_PATH / "models"

# Change this path to the video you want to test
if len(sys.argv) > 1:
    VIDEO_PATH = Path(sys.argv[1])
else:
    VIDEO_PATH = BASE_PATH / "face++dataset" / "ffpp_real" / "000.mp4"
    
# Load tuned model and scaler
scaler = joblib.load(MODEL_PATH / "tuned_face_svm_scaler.pkl")

svm_model = joblib.load(MODEL_PATH / "tuned_face_svm_model.pkl")


# Load Haar Cascade
face_detector = cv2.CascadeClassifier(str(CASCADE_PATH))

if face_detector.empty():
    raise RuntimeError("Haar Cascade could not be loaded!")


# Extract HOG and LBP features
def extract_features(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = cv2.resize(gray, (128, 128))

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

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


# Extract video-level features
def extract_video_features(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Unable to open video!")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video contains no readable frames!")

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

        # Select largest face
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
        raise RuntimeError(
            "No face detected in the selected video frames!"
        )

    video_features = np.mean(frame_features, axis=0)

    return video_features, len(frame_features)


# Main prediction
if not VIDEO_PATH.exists():
    print("ERROR: Video file not found!")
    print("Please provide a valid video path.")
    sys.exit(1)

print("DEEPREALGUARD VIDEO PREDICTION")
print("------------------------------")

print("Input video:", VIDEO_PATH.name)

try:
    features, detected_frames = extract_video_features(VIDEO_PATH)
except RuntimeError as e:
    print("ERROR:", e)
    sys.exit(1)

print("Frames with detected faces:", detected_frames, "/ 3")

# Scale features using the saved training scaler
features = features.reshape(1, -1)

features_scaled = scaler.transform(features)

# Predict
prediction = svm_model.predict(features_scaled)[0]

decision_score = svm_model.decision_function(features_scaled)[0]

print("\nPREDICTION RESULT")
print("-----------------")

if prediction == 0:
    print("Result: REAL VIDEO")
else:
    print("Result: FAKE VIDEO")

print("SVM decision score:", round(float(decision_score), 4))

print("\nPREDICTION COMPLETED")
