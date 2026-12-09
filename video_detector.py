import cv2
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.feature import hog, local_binary_pattern
from io import BytesIO


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_PATH = Path(__file__).resolve().parent

MODEL_PATH = BASE_PATH / "models"

FEATURE_PATH = BASE_PATH / "features"

CASCADE_PATH = (
    BASE_PATH
    / "cascades"
    / "haarcascade_frontalface_default.xml"
)


# --------------------------------------------------
# LOAD TRAINED MODEL AND SCALER
# --------------------------------------------------

svm_model = joblib.load(
    MODEL_PATH / "tuned_face_svm_model.pkl"
)

scaler = joblib.load(
    MODEL_PATH / "tuned_face_svm_scaler.pkl"
)


# --------------------------------------------------
# LOAD HAAR CASCADE
# --------------------------------------------------

face_cascade = cv2.CascadeClassifier(
    str(CASCADE_PATH)
)

if face_cascade.empty():

    raise RuntimeError(
        "Unable to load Haar Cascade classifier."
    )


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def extract_features(image):

    # Convert face image to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(
        gray,
        (128, 128)
    )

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

    lbp_hist = lbp_hist.astype("float")

    lbp_hist /= (
        lbp_hist.sum() + 1e-7
    )

    # Combine HOG and LBP
    features = np.concatenate(
        [
            hog_features,
            lbp_hist
        ]
    )

    return features


# --------------------------------------------------
# GROUPED SHAP EXPLANATION
# --------------------------------------------------

def generate_shap_explanation(features_scaled):

    # Load training feature data
    train_data = np.load(
        FEATURE_PATH / "face_train_data.npz"
    )

    X_train = train_data["X"]

    # Scale training features
    X_train_scaled = scaler.transform(
        X_train
    )

    # Select background samples
    background = shap.sample(
        X_train_scaled,
        10,
        random_state=42
    )

    # Baseline feature values
    baseline = np.mean(
        background,
        axis=0
    )

    # Current video features
    instance = features_scaled[0]

    # ------------------------------------------
    # GROUP FEATURES
    # ------------------------------------------

    feature_groups = []

    # 49 HOG blocks
    # Each block contains 36 HOG features
    for i in range(49):

        start = i * 36
        end = start + 36

        feature_groups.append(
            np.arange(start, end)
        )

    # 10 LBP features
    for i in range(1764, 1774):

        feature_groups.append(
            np.array([i])
        )

    total_groups = len(feature_groups)

    # ------------------------------------------
    # PREDICTION FUNCTION
    # ------------------------------------------

    def predict_group_masks(mask_matrix):

        mask_matrix = np.asarray(
            mask_matrix
        )

        if mask_matrix.ndim == 1:

            mask_matrix = mask_matrix.reshape(
                1, -1
            )

        expanded_features = np.tile(
            baseline,
            (mask_matrix.shape[0], 1)
        )

        # Restore selected feature groups
        for group_index, indices in enumerate(
            feature_groups
        ):

            expanded_features[:, indices] = (
                baseline[indices]
                +
                mask_matrix[
                    :,
                    group_index:group_index + 1
                ]
                *
                (
                    instance[indices]
                    -
                    baseline[indices]
                )
            )

        return svm_model.decision_function(
            expanded_features
        )

    # ------------------------------------------
    # KERNEL SHAP
    # ------------------------------------------

    background_masks = np.zeros(
        (1, total_groups)
    )

    explainer = shap.KernelExplainer(
        predict_group_masks,
        background_masks
    )

    shap_values = explainer.shap_values(
        np.ones(
            (1, total_groups)
        ),
        nsamples=512
    )

    shap_values = np.asarray(
        shap_values
    )

    if shap_values.ndim == 3:

        shap_values = shap_values[0]

    if shap_values.ndim == 2:

        shap_values = shap_values[0]

    # ------------------------------------------
    # FEATURE NAMES
    # ------------------------------------------

    feature_names = (
        [
            f"HOG_Block_{i + 1}"
            for i in range(49)
        ]
        +
        [
            f"LBP_Bin_{i + 1}"
            for i in range(10)
        ]
    )

    # ------------------------------------------
    # CREATE SHAP EXPLANATION
    # ------------------------------------------

    explanation = shap.Explanation(
        values=shap_values,
        base_values=float(
            np.asarray(
                explainer.expected_value
            ).reshape(-1)[0]
        ),
        data=np.ones(
            total_groups
        ),
        feature_names=feature_names
    )

    # ------------------------------------------
    # WATERFALL PLOT
    # ------------------------------------------

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(
        "SHAP Explanation - Video Prediction"
    )

    plt.tight_layout()

    image_buffer = BytesIO()

    plt.savefig(
        image_buffer,
        format="png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    image_buffer.seek(0)

    return image_buffer.getvalue()


# --------------------------------------------------
# VIDEO ANALYSIS
# --------------------------------------------------

def analyze_video(video_path):

    cap = cv2.VideoCapture(
        str(video_path)
    )

    if not cap.isOpened():

        raise ValueError(
            "Unable to open the uploaded video."
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        cap.release()

        raise ValueError(
            "The uploaded video contains no readable frames."
        )

    # Select three frames
    frame_positions = [
        int(total_frames * 0.25),
        int(total_frames * 0.50),
        int(total_frames * 0.75)
    ]

    frame_features = []

    frame_images = []

    face_images = []

    detected_frames = 0

    # ------------------------------------------
    # FRAME PROCESSING
    # ------------------------------------------

    for position in frame_positions:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            position
        )

        success, frame = cap.read()

        if not success:
            continue

        display_frame = frame.copy()

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        if len(faces) > 0:

            # Select largest detected face
            largest_face = max(
                faces,
                key=lambda face: face[2] * face[3]
            )

            x, y, w, h = largest_face

            # Draw face bounding box
            cv2.rectangle(
                display_frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Crop face from original frame
            face_crop = frame[
                y:y + h,
                x:x + w
            ]

            face_crop = cv2.resize(
                face_crop,
                (128, 128)
            )

            # Extract features
            features = extract_features(
                face_crop
            )

            frame_features.append(
                features
            )

            # Save face image for dashboard
            face_images.append(
                cv2.cvtColor(
                    face_crop,
                    cv2.COLOR_BGR2RGB
                )
            )

            detected_frames += 1

        # Save processed frame
        frame_images.append(
            cv2.cvtColor(
                display_frame,
                cv2.COLOR_BGR2RGB
            )
        )

    cap.release()

    # ------------------------------------------
    # CHECK FACE DETECTION
    # ------------------------------------------

    if len(frame_features) == 0:

        raise ValueError(
            "No face detected in the selected video frames."
        )

    # ------------------------------------------
    # VIDEO-LEVEL FEATURE AGGREGATION
    # ------------------------------------------

    video_features = np.mean(
        frame_features,
        axis=0
    )

    video_features = video_features.reshape(
        1, -1
    )

    # ------------------------------------------
    # SCALE FEATURES
    # ------------------------------------------

    features_scaled = scaler.transform(
        video_features
    )

    # ------------------------------------------
    # SVM PREDICTION
    # ------------------------------------------

    prediction = svm_model.predict(
        features_scaled
    )[0]

    decision_score = float(
        svm_model.decision_function(
            features_scaled
        )[0]
    )

    if prediction == 1:

        result = "FAKE VIDEO"

    else:

        result = "REAL VIDEO"

    # ------------------------------------------
    # SHAP EXPLANATION
    # ------------------------------------------

    shap_plot = None

    shap_error = None

    try:

        shap_plot = generate_shap_explanation(
            features_scaled
        )

    except Exception as e:

        shap_error = str(e)

    # ------------------------------------------
    # RETURN RESULTS
    # ------------------------------------------

    return {

        "result": result,

        "decision_score": decision_score,

        "detected_frames": detected_frames,

        "total_selected_frames": len(
            frame_positions
        ),

        "frame_images": frame_images,

        "face_images": face_images,

        "feature_count": len(
            video_features[0]
        ),

        "shap_plot": shap_plot,

        "shap_error": shap_error

    }