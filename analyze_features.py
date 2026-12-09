
import numpy as np
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent
FEATURE_PATH = BASE_PATH / "features"

# Load training data
data = np.load(FEATURE_PATH / "train_data.npz")

X = data["X"]
y = data["y"]

print("FEATURE ANALYSIS")
print("----------------")

print("Feature matrix shape:", X.shape)
print("Total real videos:", np.sum(y == 0))
print("Total fake videos:", np.sum(y == 1))

# Check invalid values
print("\nINVALID VALUE CHECK")
print("NaN values:", np.isnan(X).sum())
print("Infinite values:", np.isinf(X).sum())

# Check constant features
feature_std = np.std(X, axis=0)

constant_features = np.sum(feature_std == 0)

print("\nFEATURE VARIATION")
print("Total features:", X.shape[1])
print("Constant features:", constant_features)
print("Non-constant features:", X.shape[1] - constant_features)

# Separate real and fake features
real_features = X[y == 0]
fake_features = X[y == 1]

# Calculate average feature values
real_mean = np.mean(real_features, axis=0)
fake_mean = np.mean(fake_features, axis=0)

difference = np.abs(real_mean - fake_mean)

print("\nREAL VS FAKE FEATURE COMPARISON")
print("Average real feature value:", np.mean(real_mean))
print("Average fake feature value:", np.mean(fake_mean))
print("Average absolute difference:", np.mean(difference))
print("Maximum absolute difference:", np.max(difference))

# Analyze HOG and LBP separately
hog_features = X[:, :1764]
lbp_features = X[:, 1764:]

print("\nHOG ANALYSIS")
print("HOG mean:", np.mean(hog_features))
print("HOG standard deviation:", np.std(hog_features))

print("\nLBP ANALYSIS")
print("LBP mean:", np.mean(lbp_features))
print("LBP standard deviation:", np.std(lbp_features))

# Check whether feature distributions differ by class
print("\nCLASS FEATURE STATISTICS")

print("Real HOG mean:", np.mean(real_features[:, :1764]))
print("Fake HOG mean:", np.mean(fake_features[:, :1764]))

print("Real LBP mean:", np.mean(real_features[:, 1764:]))
print("Fake LBP mean:", np.mean(fake_features[:, 1764:]))

print("\nFEATURE ANALYSIS COMPLETED")
