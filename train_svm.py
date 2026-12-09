
import numpy as np
import joblib

from pathlib import Path
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_PATH = Path(__file__).resolve().parent
FEATURE_PATH = BASE_PATH / "features"
MODEL_PATH = BASE_PATH / "models"

# Load training data
train_data = np.load(FEATURE_PATH / "train_data.npz")

X_train = train_data["X"]
y_train = train_data["y"]

# Load validation data
val_data = np.load(FEATURE_PATH / "validation_data.npz")

X_val = val_data["X"]
y_val = val_data["y"]

print("TRAINING DATA:", X_train.shape)
print("VALIDATION DATA:", X_val.shape)

# Standardize features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print("\nFeature standardization completed.")

# Create SVM classifier
svm_model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    class_weight="balanced"
)

print("\nStarting SVM training...")

# Train model
svm_model.fit(X_train_scaled, y_train)

print("SVM training completed.")

# Validation predictions
y_pred = svm_model.predict(X_val_scaled)

# Evaluation
accuracy = accuracy_score(y_val, y_pred)

print("\nSVM VALIDATION RESULTS")
print("----------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        y_pred,
        target_names=["Real", "Fake"],
        zero_division=0
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Save scaler and model
joblib.dump(scaler, MODEL_PATH / "svm_scaler.pkl")
joblib.dump(svm_model, MODEL_PATH / "svm_model.pkl")

print("\nMODEL SAVED SUCCESSFULLY")
print("Saved:", MODEL_PATH / "svm_model.pkl")
print("Saved:", MODEL_PATH / "svm_scaler.pkl")
