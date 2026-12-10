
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

The dataset contains videos without audio streams. Audio analysis is handled separately in the larger DeepRealGuard system.

## 3. Dataset Splitting

A group-based splitting strategy was used to prevent related real and fake videos from appearing in different data splits.

| Split | Groups | Real | Fake | Total |
|---|---:|---:|---:|---:|
| Training | 350 | 700 | 700 | 1,400 |
| Validation | 75 | 150 | 150 | 300 |
| Testing | 75 | 150 | 150 | 300 |
| Total | 500 | 1,000 | 1,000 | 2,000 |

The same group-based split was maintained during feature preparation, model training, validation, and testing.

## 4. Video Processing

The following steps are performed on every input video:

1. Read the input video.
2. Select three frames at 25%, 50%, and 75% of the video.
3. Detect faces using Haar Cascade.
4. Select the largest detected face in each selected frame.
5. Crop the face from the original frame.
6. Resize the face image to 128 × 128 pixels.
7. Convert the cropped face to grayscale.
8. Extract HOG and LBP features.
9. Average the features from successfully processed frames to create one video-level feature vector.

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

The HOG and LBP features are concatenated to form a single feature vector for each video.

## 6. Machine Learning Algorithms

Three classifiers were trained and compared.

### Support Vector Machine (SVM)

Initial configuration:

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

StandardScaler was used for SVM and Logistic Regression. The scaler was fitted using training data only.

## 7. Initial Model Comparison

Validation accuracy before hyperparameter tuning:

| Algorithm | Validation Accuracy |
|---|---:|
| SVM | 73.67% |
| Random Forest | 67.67% |
| Logistic Regression | 66.67% |

SVM was selected because it achieved the highest validation accuracy.

## 8. SVM Hyperparameter Tuning

Hyperparameter tuning was performed on the SVM using different values of C and gamma.

The following values were tested:

- C: 0.1, 1, 10, 100
- Gamma: scale, 0.001, 0.01, 0.1
- Kernel: RBF
- Class weight: Balanced

Best parameters:

- Kernel: RBF
- C: 10
- Gamma: Scale
- Class weight: Balanced

Best validation accuracy: 74.67%

The tuned SVM and its corresponding scaler were saved for prediction.

## 9. Final Tuned Model Evaluation

The tuned SVM was evaluated using the untouched test dataset containing 300 videos.

### Test Performance

| Metric | Score |
|---|---:|
| Total test videos | 300 |
| Correct predictions | 229 |
| Incorrect predictions | 71 |
| Accuracy | 76.33% |
| Fake Precision | 76.51% |
| Fake Recall | 76.00% |
| Fake F1-score | 76.25% |

### Confusion Matrix

| Actual / Predicted | Real | Fake |
|---|---:|---:|
| Real | 115 | 35 |
| Fake | 36 | 114 |

The tuned SVM achieved 76.33% accuracy on the held-out test dataset.

## 10. Explainable AI Using SHAP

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

The generated explanation images are saved in the outputs directory.

## 11. Prediction Module

The prediction script is:

predict_video.py

It uses the tuned SVM model and its corresponding scaler to classify an input video.

It accepts a video path through the terminal.

Example:

python predict_video.py "D:\DeepRealGuard\face++dataset\ffpp_real\000.mp4"

The output includes:

- Input video filename
- Number of frames with detected faces
- Real or Fake prediction
- SVM decision score

### Individual Prediction Results

The tuned model was tested on individual real and fake videos.

| Video | Actual Class | Predicted Class | Decision Score |
|---|---|---|---:|
| 000.mp4 | Real | Real | -0.1867 |
| 000_003.mp4 | Fake | Fake | +0.3601 |

Both sample predictions were correct, and faces were detected in all three selected frames of each video.

These are sample predictions and do not represent the overall test accuracy.

## 12. Video-Level Test Pipeline

The script:

test_video_predictions.py

was used to evaluate the complete video-processing and prediction pipeline on all 300 test videos.

Final results:

- Total test videos: 300
- Successfully tested: 300
- Skipped videos: 0
- Correct predictions: 229
- Prediction accuracy: 76.33%

Predictions were saved to:

outputs/tuned_video_predictions.csv

## 13. Individual Video Explanation

The script:

explain_video_prediction.py

generates a SHAP explanation for the supplied video.

Example:

python explain_video_prediction.py "D:\DeepRealGuard\face++dataset\ffpp_fake\000_003.mp4"

Generated explanation images are saved in the outputs directory.

## 14. Error Handling

The prediction module handles:

- Invalid video paths
- Videos that cannot be opened
- Videos with no readable frames
- Videos where no face is detected in the selected frames

Appropriate error messages are displayed when video processing cannot continue.

## 15. Streamlit Dashboard

A Streamlit-based web application was developed to provide an interactive interface for the DeepRealGuard video detection module.

### Dashboard Features

- Video upload: Allows users to upload video files for analysis.
- Video preview: Displays the uploaded video.
- Face detection: Shows selected video frames with detected faces.
- Feature extraction: Extracts 1,774 handcrafted HOG and LBP features.
- Video classification: Uses the tuned RBF SVM model to classify videos as REAL or FAKE.
- Decision score: Displays the SVM decision score to indicate the direction and magnitude of the model's decision.
- Explainable AI: Uses grouped SHAP explanations to show which feature groups influenced the prediction.
- Analysis summary: Presents the prediction and processing information.

The dashboard separates video prediction from explainability. If SHAP explanation generation fails, the prediction can still be displayed.

## 16. Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Scikit-image
- SHAP
- Matplotlib
- Joblib

## 17. Limitations and Future Improvements

### Current Limitations

- The current video branch uses handcrafted HOG and LBP features rather than deep learning representations.
- The model depends on successful face detection using Haar Cascade.
- The video classifier was trained and evaluated using a limited dataset of 2,000 videos.
- The current model provides video-level classification rather than identifying exact manipulated frames or facial regions.
- The video dataset does not contain audio streams, so audio analysis is not included in this branch.
- The model may not generalize equally well to all deepfake generation techniques and video compression conditions.

### Future Improvements

- Integrate audio-based deepfake detection.
- Develop image and text detection branches.
- Combine modality predictions using a multimodal fusion approach.
- Improve face detection and feature extraction techniques.
- Explore advanced machine learning and deep learning models.
- Extend explainability to frame-level and region-level analysis.
- Add provenance tracking to improve media authenticity verification.

## 18. Conclusion

The video detection module implements a traditional Machine Learning approach for deepfake detection.

It combines Haar Cascade face detection, HOG and LBP feature extraction, and an RBF-kernel Support Vector Machine classifier.

Three machine learning algorithms were compared, and SVM achieved the best initial validation performance.

Hyperparameter tuning improved the validation accuracy from 73.67% to 74.67%.

The tuned SVM achieved 76.33% accuracy on the held-out test dataset containing 300 videos.

SHAP provides feature-level explanations for individual predictions, improving the interpretability of the model.

This module forms the video-processing component of the larger DeepRealGuard multi-modal deepfake detection system.
