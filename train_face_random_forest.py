
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib


BASE_PATH = Path(__file__).resolve().parent

FEATURE_PATH = BASE_PATH / "features"
MODEL_PATH = BASE_PATH / "models"

MODEL_PATH.mkdir(exist_ok=True)


# Load training data
train_data = np.load(FEATURE_PATH / "face_train_data.npz")

X_train = train_data["X"]
y_train = train_data["y"]


# Load validation data
val_data = np.load(FEATURE_PATH / "face_validation_data.npz")

X_val = val_data["X"]
y_val = val_data["y"]


print("FACE-BASED RANDOM FOREST TRAINING")
print("---------------------------------")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


# Train model
print("\nTraining Random Forest model...")

rf_model.fit(X_train, y_train)


# Validation prediction
y_pred = rf_model.predict(X_val)


# Evaluation
accuracy = accuracy_score(y_val, y_pred)

print("\nFACE-BASED RANDOM FOREST RESULTS")
print("--------------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        y_pred,
        target_names=["Real", "Fake"]
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred))


# Save model
joblib.dump(
    rf_model,
    MODEL_PATH / "face_random_forest_model.pkl"
)

print("\nModel saved successfully!")
print(
    "Model:",
    MODEL_PATH / "face_random_forest_model.pkl"
)
