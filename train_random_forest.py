
import numpy as np
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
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

# Create Random Forest classifier
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nStarting Random Forest training...")

# Train model
rf_model.fit(X_train, y_train)

print("Random Forest training completed.")

# Validation predictions
y_pred = rf_model.predict(X_val)

# Evaluation
accuracy = accuracy_score(y_val, y_pred)

print("\nRANDOM FOREST VALIDATION RESULTS")
print("--------------------------------")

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

# Save model
joblib.dump(
    rf_model,
    MODEL_PATH / "random_forest_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY")
print("Saved:", MODEL_PATH / "random_forest_model.pkl")
