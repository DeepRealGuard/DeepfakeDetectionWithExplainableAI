
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

from pathlib import Path


BASE_PATH = Path(__file__).resolve().parent

FEATURE_PATH = BASE_PATH / "features"
MODEL_PATH = BASE_PATH / "models"
OUTPUT_PATH = BASE_PATH / "outputs"

OUTPUT_PATH.mkdir(exist_ok=True)


# Load training and test datasets
train_data = np.load(FEATURE_PATH / "face_train_data.npz")
test_data = np.load(FEATURE_PATH / "face_test_data.npz")

X_train = train_data["X"]
X_test = test_data["X"]
y_test = test_data["y"]
filenames = test_data["filenames"]


# Load trained SVM and scaler
scaler = joblib.load(MODEL_PATH / "face_svm_scaler.pkl")
svm_model = joblib.load(MODEL_PATH / "face_svm_model.pkl")


# Scale the training and test features
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Select one real and one fake test video
real_index = np.where(y_test == 0)[0][0]
fake_index = np.where(y_test == 1)[0][0]

selected_indices = [real_index, fake_index]

X_explain = X_test_scaled[selected_indices]

selected_filenames = filenames[selected_indices]
selected_labels = y_test[selected_indices]


print("SHAP EXPLANATION")
print("----------------")
print("Real video:", selected_filenames[0])
print("Fake video:", selected_filenames[1])


# SVM decision score function
# Positive score indicates Fake; negative indicates Real
def predict_function(data):
    return svm_model.decision_function(data)


# Select a small background sample from training data
background = shap.sample(
    X_train_scaled,
    10,
    random_state=42
)


print("\nCreating SHAP explainer...")

explainer = shap.KernelExplainer(
    predict_function,
    background
)


# Calculate SHAP values
print("Calculating SHAP values...")

shap_values = explainer.shap_values(
    X_explain,
    nsamples=50
)


shap_values = np.asarray(shap_values)

if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 0]


# Create feature names
feature_names = (
    [f"HOG_{i+1}" for i in range(1764)] +
    [f"LBP_{i+1}" for i in range(10)]
)


# Save SHAP summary plot
plt.figure()

shap.summary_plot(
    shap_values,
    X_explain,
    feature_names=feature_names,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.title("Top 20 Features Influencing SVM Predictions")

plt.tight_layout()

summary_file = OUTPUT_PATH / "face_svm_shap_summary.png"

plt.savefig(summary_file, dpi=300, bbox_inches="tight")
plt.close()


# Save individual explanations
for i in range(len(selected_indices)):

    explanation = shap.Explanation(
        values=shap_values[i],
        base_values=explainer.expected_value,
        data=X_explain[i],
        feature_names=feature_names
    )

    plt.figure()

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(
        f"SHAP Explanation - {selected_filenames[i]}"
    )

    plt.tight_layout()

    output_file = OUTPUT_PATH / f"shap_{selected_filenames[i]}.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()


print("\nSHAP EXPLANATION COMPLETED")
print("--------------------------")
print("Summary plot:", summary_file)
print("Individual explanations saved in:", OUTPUT_PATH)
