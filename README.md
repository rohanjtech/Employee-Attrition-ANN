# Employee Attrition Prediction using Artificial Neural Networks (PyTorch)

<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</p>

A deep learning pipeline that predicts employee attrition from HR data, built end-to-end in PyTorch — from raw tabular data to a deployable, checkpointed model with threshold-tuned decision boundaries.

---

## 📚 Table of Contents

- [Project Overview](#-project-overview)
- [Project Workflow](#-project-workflow)
- [Model Architecture](#-model-architecture)
- [Project Visualization](#-project-visualization)
- [Training Configuration](#-training-configuration)
- [Results](#-results)
- [Key Insights](#-key-insights)
- [Tech Stack](#-tech-stack)
- [How to Run](#-how-to-run)
- [Project Files](#-project-files)
- [Future Work](#-future-work)
- [License](#-license)

---

## 📌 Project Overview

Employee attrition is a binary classification problem with real business cost: failing to flag at-risk employees is expensive, and over-flagging erodes trust in the model. This project builds a fully connected Artificial Neural Network (ANN) to estimate the probability that an employee will leave, using demographic, compensation, and engagement features from IBM's HR Analytics dataset.

The focus of this project is **ANN design and training mechanics** — architecture choices, loss functions, learning rate scheduling, regularization, and decision-threshold calibration — rather than algorithm selection across model families.

**Problem type:** Binary classification (Attrition: Yes / No)
**Framework:** PyTorch
**Dataset size:** 1,470 employees × 35 raw features
**Class balance:** ~84% No / ~16% Yes (imbalanced)

---

## 🔄 Project Workflow

```text
IBM HR Dataset
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Feature Engineering
        │
        ▼
Data Preprocessing
(StandardScaler + OneHotEncoder)
        │
        ▼
Train / Validation / Test Split
        │
        ▼
TensorDataset & DataLoader
        │
        ▼
ANN Model (PyTorch)
        │
        ▼
Training
(Early Stopping + LR Scheduler)
        │
        ▼
Model Evaluation
        │
        ▼
Threshold Tuning
        │
        ▼
Save Model & Inference
```

---

## 🗂️ Project Workflow Summary

| Stage | Section | Description |
|---|---|---|
| 1 | Exploratory Data Analysis | Null checks, class balance, univariate/bivariate analysis, correlation & skewness |
| 2 | Feature Engineering | Derived features: `ExperienceLevel`, `IncomeLevel`, `TenureGroup`, `AgeGroup`, `OvertimeRisk` |
| 3 | Preprocessing | Train/val/test split, `ColumnTransformer` (StandardScaler + OneHotEncoder) |
| 4 | Tensor Pipeline | Conversion to PyTorch tensors, `TensorDataset`, `DataLoader` (batch size 32) |
| 5 | Model Architecture | Fully connected ANN (`EmployeeAttritionANN`) |
| 6 | Training Loop | Adam optimizer, `ReduceLROnPlateau`, early stopping, best-checkpoint saving |
| 7 | Evaluation | Confusion matrix, classification report, ROC-AUC, decision threshold comparison |
| 8 | Model Persistence & Inference | `state_dict` save/load, single-sample prediction |

---

## 🧠 Model Architecture

```
Input (68 features after encoding)
    │
    ▼
Linear(input_dim → 64) → ReLU → Dropout(0.3)
    │
    ▼
Linear(64 → 32) → ReLU → Dropout(0.2)
    │
    ▼
Linear(32 → 1)  →  raw logit (passed to BCEWithLogitsLoss)
```

**Design choices:**
- **`BCEWithLogitsLoss`** used instead of `Sigmoid + BCELoss` for numerical stability.
- **Dropout (0.3 / 0.2)** applied after each hidden layer to reduce overfitting on a relatively small (1,470-row) dataset.
- **Progressive width reduction (64 → 32 → 1)** to compress feature representations toward the decision boundary.

---

## 🖼️ Project Visualization

### 🎯 Confusion Matrix

![Confusion Matrix](images/results/confusion_matrix.png)

### 📈 ROC Curve

![ROC Curve](images/results/roc_curve.png)

### 🔧 Feature Engineering

![Feature Engineering](images/feature_engineering/engineered_feature_analysis.png)

---

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam (`lr=0.001`) |
| Loss Function | `BCEWithLogitsLoss` |
| LR Scheduler | `ReduceLROnPlateau` (factor=0.5, patience=3) |
| Batch Size | 32 |
| Max Epochs | 100 |
| Early Stopping | Patience = 10 (on validation loss) |
| Checkpointing | Best validation-loss epoch saved (model + optimizer + scheduler state) |
| Random Seed | 42 (NumPy + PyTorch) |

Training converged and triggered early stopping at **epoch 18**, with the best validation loss (**0.3551**) recorded at **epoch 8** — the checkpointed model corresponds to this epoch, not the final one.

![Training vs Validation Loss](images/results/loss_curve.png)

---

## 🏆 Final Model Performance

| Metric | Value |
|---------|------:|
| Task | Binary Classification |
| Framework | PyTorch |
| Accuracy | **87.78%** |
| ROC-AUC | **0.8404** |
| Best Validation Loss | **0.3551** |
| Best Epoch | **8** |

---

## 📊 Results

### Threshold Comparison (Test Set, n = 221)

| Metric | Threshold = 0.50 | Threshold = 0.35 |
|---|---|---|
| Accuracy | 0.8778 | 0.8688 |
| Precision (weighted) | 0.8667 | 0.8673 |
| Recall (weighted) | 0.8778 | 0.8688 |
| F1 Score (weighted) | 0.8686 | 0.8680 |

### Class-Level Performance (Attrition = Yes)

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.50 | 0.68 | 0.47 | 0.56 |
| 0.35 | 0.60 | 0.58 | 0.59 |

**ROC-AUC: 0.8404** — indicates strong class separability independent of any single threshold choice.

> **Note:** Weighted-average metrics are dominated by the majority class. The class-level breakdown above is the more meaningful lens for this imbalanced problem, since correctly identifying at-risk employees (Attrition = Yes) is the primary business objective. Lowering the threshold from 0.50 to 0.35 trades a small amount of overall accuracy for materially better recall on the minority class.

---

## 🔍 Key Insights

- Attrition is strongly associated with **overtime, single marital status, frequent business travel, lower income, and shorter tenure**.
- The correlation heatmap shows limited multicollinearity outside of naturally related tenure/experience variables.
- Most numerical features are moderately skewed; experience- and income-related fields are the most heavily right-skewed.
- The model's decision threshold materially changes the precision/recall trade-off — the default 0.50 threshold is not necessarily the right operating point for an HR retention use case, where recall on at-risk employees typically matters more than raw accuracy.

---

## 🛠️ Tech Stack

- **Data processing:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Preprocessing:** `scikit-learn` (`StandardScaler`, `OneHotEncoder`, `ColumnTransformer`)
- **Deep Learning:** `PyTorch` (`nn.Module`, `DataLoader`, `TensorDataset`, LR scheduling)
- **Evaluation:** `scikit-learn.metrics` (ROC-AUC, confusion matrix, classification report)

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the dataset inside the dataset/ folder
#    dataset/WA_Fn-UseC_-HR-Employee-Attrition.csv

# 3. Run the notebook top to bottom
jupyter notebook notebook/Employee_Attrition_ANN.ipynb
```

A saved model is produced at `models/employee_attrition_ann.pth` and can be reloaded directly for inference without retraining:

```python
model = EmployeeAttritionANN(input_dim=68)
model.load_state_dict(torch.load("models/employee_attrition_ann.pth"))
model.eval()
```

---

## 📁 Project Files

```
Employee-Attrition-ANN/
│
├── dataset/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── notebook/
│   └── Employee_Attrition_ANN.ipynb
│
├── models/
│   ├── employee_attrition_ann.pth
│   └── checkpoint.pth
│
├── images/
│   ├── eda/
│   │   ├── target_attrition.png
│   │   ├── gender_attrition.png
│   │   ├── categorical_feature_analysis.png
│   │   ├── numerical_feature_analysis.png
│   │   └── correlation_heatmap.png
│   │
│   ├── feature_engineering/
│   │   └── engineered_feature_analysis.png
│   │
│   └── results/
│       ├── confusion_matrix.png
│       ├── roc_curve.png
│       └── loss_curve.png
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## 🔭 Future Work

- Introduce **class-weighted loss** (`pos_weight` in `BCEWithLogitsLoss`) as an alternative to post-hoc threshold tuning.
- Fit feature-engineered bins (e.g. income quartiles) strictly on the training split to eliminate any pre-split leakage.
- Explore **architecture variants** (depth, width, BatchNorm, weight initialization) with side-by-side validation-loss comparisons.
- Add **k-fold cross-validation** to assess result stability given the relatively small dataset size.
- Package inference into a lightweight API (FastAPI/Flask) for deployment.

---

## 📄 License

This project is licensed under the **MIT License**.

The IBM HR Analytics Employee Attrition dataset is publicly available and is used solely for educational and research purposes.
