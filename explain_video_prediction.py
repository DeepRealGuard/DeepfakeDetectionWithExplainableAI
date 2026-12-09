
import sys
import cv2
import shap
import joblib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.feature import hog, local_binary_pattern


# Project paths
BASE_PATH = Path(__file__).resolve().parent

FEATURE_PATH = BASE_PATH / "features"
MODEL_PATH = BASE_PATH / "models"
OUTPUT_PATH = BASE_PATH / "outputs"

CASCADE_PATH = BASE_PATH / "cascades" / "haarcascade_frontalface_default.xml"

OUTPUT_PATH.mkdir(exist_ok=True)


# Get video path from terminal
if len(sys.argv) < 2:
    print("Please provide a video path.")
    sys.exit(1)

VIDEO_PATH = Path(sys.argv[1])

if not VIDEO_PATH.exists():
    print("ERROR: Video file not found!")
    sys.exit(1)


# Load trained model and scaler
scaler = joblib.load(MODEL_PATH / "face_svm_scaler.pkl")
svm_model = joblib.load(MODEL_PATH / "face_svm_model.pkl")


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


# Extract features from video
def extract_video_features(video_path):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Unable to open video!")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video contains no readable frames!")

    positions = [
        int(total_frames * 0.25),
        int(total_frames * 0.50),
        int(total_frames * 0.75)
    ]

    frame_features = []

    for position in positions:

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
        raise RuntimeError("No face detected in selected frames!")

    return np.mean(frame_features, axis=0), len(frame_features)


# Main explanation
print("DEEPREALGUARD VIDEO EXPLANATION")
print("--------------------------------")

print("Input video:", VIDEO_PATH.name)

try:
    video_features, detected_frames = extract_video_features(VIDEO_PATH)
except RuntimeError as e:
    print("ERROR:", e)
    sys.exit(1)

print("Faces detected in frames:", detected_frames, "/ 3")


# Scale video features
X_video = video_features.reshape(1, -1)
X_video_scaled = scaler.transform(X_video)


# Predict using trained SVM
prediction = svm_model.predict(X_video_scaled)[0]

decision_score = svm_model.decision_function(X_video_scaled)[0]

if prediction == 0:
    result = "REAL VIDEO"
else:
    result = "FAKE VIDEO"

print("\nPREDICTION RESULT")
print("-----------------")
print("Result:", result)
print("SVM decision score:", round(float(decision_score), 4))


# Load training features for SHAP background
train_data = np.load(FEATURE_PATH / "face_train_data.npz")

X_train = train_data["X"]

X_train_scaled = scaler.transform(X_train)

background = shap.sample(
    X_train_scaled,
    10,
    random_state=42
)


# SVM decision function
def predict_function(data):
    return svm_model.decision_function(data)


print("\nCreating SHAP explainer...")

explainer = shap.KernelExplainer(
    predict_function,
    background
)


print("Calculating SHAP values...")

shap_values = explainer.shap_values(
    X_video_scaled,
    nsamples=50
)

if isinstance(shap_values, list):
    shap_values = shap_values[0]

shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 0]

if shap_values.ndim == 1:
    shap_values = shap_values.reshape(1, -1)


# Feature names
feature_names = (
    [f"HOG_{i+1}" for i in range(1764)] +
    [f"LBP_{i+1}" for i in range(10)]
)


# Create individual SHAP explanation
explanation = shap.Explanation(
    values=shap_values[0],
    base_values=float(np.asarray(explainer.expected_value).reshape(-1)[0]),
    data=X_video_scaled[0],
    feature_names=feature_names
)


# Generate waterfall plot
plt.figure(figsize=(10, 7))

shap.plots.waterfall(
    explanation,
    max_display=15,
    show=False
)

plt.title("SHAP Explanation - " + VIDEO_PATH.name)

plt.tight_layout()

output_file = OUTPUT_PATH / f"shap_prediction_{VIDEO_PATH.stem}.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("\nEXPLANATION COMPLETED")
print("---------------------")
print("Prediction:", result)
print("SHAP explanation saved at:", output_file)
