
import numpy as np
import joblib

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


BASE_PATH = Path(__file__).resolve().parent

FEATURE_PATH = BASE_PATH / "features"
MODEL_PATH = BASE_PATH / "models"


# Load test dataset
test_data = np.load(FEATURE_PATH / "face_test_data.npz")

X_test = test_data["X"]
y_test = test_data["y"]


# Load trained SVM and scaler
scaler = joblib.load(MODEL_PATH / "face_svm_scaler.pkl")

svm_model = joblib.load(MODEL_PATH / "face_svm_model.pkl")


print("FACE-BASED SVM TEST EVALUATION")
print("------------------------------")

print("Test data shape:", X_test.shape)
print("Real videos:", np.sum(y_test == 0))
print("Fake videos:", np.sum(y_test == 1))


# Apply previously fitted scaler
X_test_scaled = scaler.transform(X_test)


# Predict test labels
y_pred = svm_model.predict(X_test_scaled)


# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)


print("\nFINAL TEST RESULTS")
print("------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))


print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Real", "Fake"]
    )
)


print("CONFUSION MATRIX")

print(confusion_matrix(y_test, y_pred))


print("\nTEST EVALUATION COMPLETED")
