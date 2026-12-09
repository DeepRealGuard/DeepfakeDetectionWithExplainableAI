
# DeepRealGuard - Video Deepfake Detection Module

## 1. Overview

The video detection module identifies whether an input video is Real or Fake using Machine Learning techniques.

The module uses face detection, handcrafted feature extraction, and a Support Vector Machine (SVM) classifier.

It also uses SHAP (SHapley Additive exPlanations) to explain the features influencing individual predictions.

## 2. Dataset Description

Dataset: FaceForensics++ derived face++dataset

Total videos: 2,000

- Real videos: 1,000
- Fake videos: 1,000

The videos are stored in:

- face++dataset/ffpp_real
- face++dataset/ffpp_fake

## 3. Dataset Splitting

A group-based splitting strategy was used to prevent related real and fake videos from appearing in different data splits.

| Split | Groups | Real | Fake | Total |
|---|---:|---:|---:|---:|
| Training | 350 | 700 | 700 | 1,400 |
| Validation | 75 | 150 | 150 | 300 |
| Testing | 75 | 150 | 150 | 300 |
| Total | 500 | 1,000 | 1,000 | 2,000 |

## 4. Video Processing

The following steps are performed on every input video:

1. Read the input video.
2. Select three frames at 25%, 50%, and 75% of the video.
3. Detect faces using Haar Cascade.
4. Select the largest detected face in each selected frame.
5. Crop the face.
6. Resize the face image to 128 × 128 pixels.
7. Extract HOG and LBP features.
8. Average the features from successfully processed frames.

## 5. Feature Extraction Algorithms

### HOG - Histogram of Oriented Gradients

HOG extracts gradient and edge information from facial images.

Configuration:

- Orientations: 9
- Pixels per cell: 16 × 16
- Cells per block: 2 × 2
- Block normalization: L2-Hys
- Feature count: 1,764

### LBP - Local Binary Patterns

LBP extracts local texture patterns from facial images.

Configuration:

- P = 8
- R = 1
- Method: Uniform
- Histogram bins: 10
- Feature count: 10

### Combined Features

HOG features: 1,764

LBP features: 10

Total: 1,774 features per video.

## 6. Machine Learning Algorithms

Three classifiers were trained and compared.

### Support Vector Machine (SVM)

- Kernel: RBF
- C: 1.0
- Gamma: Scale
- Class weight: Balanced

### Random Forest

- Estimators: 200
- Maximum features: sqrt
- Minimum samples per leaf: 2
- Class weight: Balanced

### Logistic Regression

- Maximum iterations: 1,000
- Class weight: Balanced

StandardScaler was used for SVM and Logistic Regression.

## 7. Model Comparison

Validation accuracy:

| Algorithm | Validation Accuracy |
|---|---:|
| SVM | 73.67% |
| Random Forest | 67.67% |
| Logistic Regression | 66.67% |

SVM was selected because it achieved the highest validation accuracy.

## 8. Final Model Evaluation

The selected SVM was evaluated using the untouched test dataset containing 300 videos.

| Metric | Score |
|---|---:|
| Accuracy | 71.67% |
| Fake Precision | 71.81% |
| Fake Recall | 71.33% |
| Fake F1-score | 71.57% |

Confusion Matrix:

| Actual / Predicted | Real | Fake |
|---|---:|---:|
| Real | 108 | 42 |
| Fake | 43 | 107 |

## 9. Explainable AI Using SHAP

SHAP was integrated to explain individual SVM predictions.

The KernelExplainer method was used with:

- Background samples: 10
- SHAP samples: 50
- Features explained: 1,774

SHAP generates waterfall plots showing how individual HOG and LBP features influence the SVM decision score.

Interpretation:

- Positive SHAP contributions push the decision towards Fake.
- Negative SHAP contributions push the decision towards Real.

SHAP explains feature influence. It does not identify exact manipulated pixels or facial regions.

## 10. Prediction Module

The prediction script is:

predict_video.py

It accepts a video path through the terminal.

Example:

python predict_video.py "D:\DeepRealGuard\face++dataset\ffpp_real\000.mp4"

The output includes:

- Input video filename
- Number of frames with detected faces
- Real or Fake prediction
- SVM decision score

## 11. Individual Video Explanation

The script:

explain_video_prediction.py

Generates a SHAP waterfall plot for the supplied video.

Example:

python explain_video_prediction.py "D:\DeepRealGuard\face++dataset\ffpp_fake\000_003.mp4"

Generated explanation images are saved in the outputs directory.

## 12. Error Handling

The prediction module handles:

- Invalid video paths
- Videos that cannot be opened
- Videos with no readable frames
- Videos where no face is detected in the selected frames

## 13. Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- Scikit-image
- SHAP
- Matplotlib
- Joblib

## 14. Conclusion

The video detection module implements a traditional Machine Learning approach for deepfake detection.

It combines face detection, HOG and LBP feature extraction, and SVM classification.

SHAP provides explanations for individual predictions, improving the interpretability of the model.

The selected SVM achieved 71.67% accuracy on the held-out test dataset.

This module forms the video-processing component of the larger DeepRealGuard multi-modal deepfake detection system.
