
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from itertools import product
import joblib

print("LOADING DATASETS")
print("----------------")

train_data = np.load("features/face_train_data.npz")
val_data = np.load("features/face_validation_data.npz")

X_train = train_data["X"]
y_train = train_data["y"]

X_val = val_data["X"]
y_val = val_data["y"]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Feature count:", X_train.shape[1])

print("\nSCALING FEATURES")
print("----------------")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

C_values = [0.1, 1, 10, 100]
gamma_values = ["scale", 0.001, 0.01, 0.1]

best_accuracy = 0
best_model = None
best_params = None

print("\nSVM HYPERPARAMETER TUNING")
print("-------------------------")

for C, gamma in product(C_values, gamma_values):

    model = SVC(
        kernel="rbf",
        C=C,
        gamma=gamma,
        class_weight="balanced"
    )

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, predictions)

    print(
        f"C={C}, gamma={gamma}, "
        f"Validation Accuracy={accuracy * 100:.2f}%"
    )

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_params = {"C": C, "gamma": gamma}

print("\nBEST SVM CONFIGURATION")
print("----------------------")
print("Best parameters:", best_params)
print(f"Best validation accuracy: {best_accuracy * 100:.2f}%")

print("\nCLASSIFICATION REPORT")
print("---------------------")
print(classification_report(
    y_val,
    best_model.predict(X_val_scaled),
    target_names=["Real", "Fake"]
))

joblib.dump(best_model, "models/tuned_face_svm_model.pkl")
joblib.dump(scaler, "models/tuned_face_svm_scaler.pkl")

print("Tuned model saved successfully!")
