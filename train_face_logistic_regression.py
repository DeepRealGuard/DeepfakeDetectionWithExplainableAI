
import numpy as np
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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


print("FACE-BASED LOGISTIC REGRESSION TRAINING")
print("---------------------------------------")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# Feature scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)


# Create Logistic Regression model
lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)


# Train model
print("\nTraining Logistic Regression model...")

lr_model.fit(X_train_scaled, y_train)


# Validation prediction
y_pred = lr_model.predict(X_val_scaled)


# Evaluation
accuracy = accuracy_score(y_val, y_pred)

print("\nFACE-BASED LOGISTIC REGRESSION RESULTS")
print("--------------------------------------")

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


# Save model and scaler
joblib.dump(
    scaler,
    MODEL_PATH / "face_logistic_scaler.pkl"
)

joblib.dump(
    lr_model,
    MODEL_PATH / "face_logistic_model.pkl"
)


print("\nModel saved successfully!")

print("Scaler:", MODEL_PATH / "face_logistic_scaler.pkl")
print("Model:", MODEL_PATH / "face_logistic_model.pkl")
