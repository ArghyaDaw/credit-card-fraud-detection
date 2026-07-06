<div align="center">

#  Credit Card Fraud Detection using Deep Neural Networks

### Intelligent Financial Fraud Detection with Deep Learning & Machine Learning

<img src="images/credit_crad_fraud_banner.png" width="100%" alt="Project Banner">

<p>
<img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python">
<img src="https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow">
<img src="https://img.shields.io/badge/Scikit--Learn-Latest-F7931E?style=for-the-badge&logo=scikitlearn">
<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge">
<img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge">
</p>

</div>

---

#  Project Overview

Financial fraud has become one of the most critical challenges in today's digital payment ecosystem. Traditional fraud detection methods often fail to identify sophisticated fraudulent transactions due to the highly imbalanced nature of financial datasets.

This project presents a **Deep Neural Network (DNN)** based approach for detecting fraudulent credit card transactions and compares its performance with three widely used Machine Learning algorithms:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)

To address the severe class imbalance, **SMOTE (Synthetic Minority Oversampling Technique)** was applied before training the models.

---

#  Objectives

- Detect fraudulent credit card transactions accurately.
- Handle highly imbalanced datasets using SMOTE.
- Compare Deep Learning with traditional Machine Learning models.
- Evaluate models using multiple performance metrics.
- Build a reusable and well-structured machine learning project.

---

#  Key Features

✔ Data Cleaning & Preprocessing

✔ Feature Scaling

✔ Train-Test Split

✔ SMOTE for Class Balancing

✔ Deep Neural Network (TensorFlow/Keras)

✔ Logistic Regression

✔ Random Forest

✔ Support Vector Machine

✔ ROC Curve Analysis

✔ Confusion Matrix Visualization

✔ Precision–Recall Analysis

✔ Comparative Performance Evaluation

---

#  Dataset

The project uses the **Credit Card Fraud Detection Dataset** containing anonymized credit card transaction records.

### Target Classes

| Class | Meaning |
|-------|----------|
| 0 | Legitimate Transaction |
| 1 | Fraudulent Transaction |

> Due to dataset licensing and file size limitations, the dataset is not included in this repository.

---

#  Technologies Used

- Python
- TensorFlow / Keras
- Scikit-Learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Imbalanced-Learn (SMOTE)


#  Project Workflow

Dataset
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Scaling
      │
      ▼
Train-Test Split
      │
      ▼
SMOTE
      │
      ▼
Deep Neural Network
      │
      ▼
Machine Learning Models
      │
      ▼
Evaluation
      │
      ▼
Performance Comparison



#  Deep Neural Network Architecture

The proposed neural network consists of:

- Dense Layers
- Batch Normalization
- Dropout Regularization
- ReLU Activation
- Sigmoid Output Layer

Optimizer:

- Adam

Loss Function:

- Binary Cross Entropy

Evaluation Metrics:

- ROC-AUC
- Precision
- Recall

# models

fraud_detection_model.keras

#  Experimental Results

The proposed models were evaluated on the test dataset using **ROC-AUC, Precision, Recall, F1-Score, and Accuracy**. Performance comparison is shown below.

| Model | ROC-AUC | Precision (Fraud) | Recall (Fraud) | F1-Score | Accuracy |
|:------|:-------:|:-----------------:|:--------------:|:--------:|:--------:|
|  Deep Neural Network | **0.9924** | 0.39 | **0.97** | 0.55 | **99.9%** |
|  Logistic Regression | 0.9975 | 0.16 | **0.97** | 0.27 | 98.0% |
|  Random Forest | **0.9996**  | **0.96**  | 0.87 | **0.91**  | **99.9%** |
|  Support Vector Machine | 0.9964 | 0.68 | 0.83 | 0.75 | **99.9%** |



##  Performance Analysis

###  Random Forest
- Achieved the **highest ROC-AUC (0.9996)**.
- Produced the **best Precision (0.96)** and **F1-Score (0.91)**.
- Generated the fewest false positives while maintaining excellent fraud detection capability.

###  Deep Neural Network
- Successfully learned complex transaction patterns.
- Achieved **97% Recall**, meaning it detected almost all fraudulent transactions.
- Suitable for scenarios where **missing fraudulent transactions is more costly than investigating additional alerts**.

###  Logistic Regression
- Served as a strong baseline model.
- High Recall but comparatively low Precision due to more false positive predictions.

###  Support Vector Machine
- Delivered balanced performance.
- Achieved good Precision and Recall while maintaining excellent overall accuracy.



##  Key Findings

-  SMOTE effectively handled the severe class imbalance.
-  All models achieved excellent overall accuracy.
-  Random Forest achieved the strongest overall performance.
-  The Deep Neural Network demonstrated excellent fraud detection capability with very high Recall.
-  Comparative evaluation shows that both Machine Learning and Deep Learning approaches are highly effective for credit card fraud detection.


#  Visual Results

## ROC Curve

<img src="outputs/ROC_curve.png" width="700">



## Confusion Matrix

<img src="outputs/Confusion_matrix_dnn.png" width="500">



## Precision-Recall Curve

<img src="outputs/Precision-Recall_Curve.png" width="700">



## Model Comparison

<img src="outputs/Model_Performance_Comparison.png" width="700">



#  Installation

Clone the repository


git clone https://github.com/ArghyaDaw/credit-card-fraud-detection.git


Move to project directory

```bash
cd credit-card-fraud-detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

#  Usage

Open

```
notebook/fraud_college_update.py
```

Run all notebook cells sequentially.

Alternatively, use the modular Python files inside the `src/` directory.

---

#  Future Scope

Possible future improvements include:

- XGBoost
- LightGBM
- CatBoost
- Explainable AI (SHAP)
- Streamlit Web Dashboard
- REST API Deployment
- Docker Containerization
- Real-Time Fraud Detection

---

#  Documentation

A detailed project report is included in:

```
Documentation_of_Fraud_Detection.pdf
```

---

#  Contributing

Contributions are welcome.

Please read **CONTRIBUTING.md** before creating a Pull Request.

---

#  License

This project is licensed under the **MIT License**.

See the **LICENSE** file for more details.

---

#  Author

**Arghya Daw**

GitHub: https://github.com/ArghyaDaw

---

<div align="center">

###  If you found this project useful, please consider giving it a Star!

</div>
