
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

print("LOADING TEST DATA")
print("-----------------")

test_data = np.load("features/face_test_data.npz")

X_test = test_data["X"]
y_test = test_data["y"]

print("Test samples:", len(X_test))

print("\nLOADING TUNED SVM")
print("-----------------")

model = joblib.load("models/tuned_face_svm_model.pkl")
scaler = joblib.load("models/tuned_face_svm_scaler.pkl")

X_test_scaled = scaler.transform(X_test)

print("\nEVALUATING MODEL")
print("----------------")

predictions = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Precision (Fake): {precision:.4f}")
print(f"Recall (Fake): {recall:.4f}")
print(f"F1 Score (Fake): {f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("---------------------")

print(classification_report(
    y_test,
    predictions,
    target_names=["Real", "Fake"]
))

print("CONFUSION MATRIX")
print("----------------")

print(confusion_matrix(y_test, predictions))
