# Obesity Level Detector: A Comparative Study of Anthropometric, Demographic, and Lifestyle Features in the Dhaka Obesity Dataset

**Part: Dataset Inspection, Exploratory Data Analysis and Logistic Regression Baseline**

CSE 445 – Machine Learning · Section 7 · Group 11 · North South University, Dhaka, Bangladesh

---

## Quick summary

| Item | Result |
|---|---|
| Dataset | Dhaka Obesity Dataset, 2,182 records, 17 columns |
| After cleaning | 2,157 records (25 duplicates removed) |
| Task | Multiclass classification, 6 obesity levels |
| Model | Logistic Regression |
| Week 1 result (leaky, all raw features) | 88.19% accuracy |
| Final result, with BMI (Experiment A, leaky) | 94.7% accuracy |
| Final result, lifestyle only (Experiment B, honest) | **62.3% accuracy**, macro-F1 0.632 |

## Contents

1. [My role](#1-my-role)
2. [Stage 1: Week 1 work](#2-stage-1-week-1-work)
3. [Stage 2: Final integrated work](#3-stage-2-final-integrated-work)
4. [Contribution to the Streamlit app](#4-contribution-to-the-streamlit-app)
5. [Tools and technologies](#5-tools-and-technologies)
6. [Deliverables](#6-deliverables)
7. [Folder contents and how to run](#7-folder-contents-and-how-to-run)
8. [Limitations](#8-limitations)
9. [Conclusion](#9-conclusion)
10. [Disclaimer](#10-disclaimer)

---

## 1. My role

| Area | What I did |
|---|---|
| Dataset inspection | Loaded and inspected the data, checked structure, types, missing values and duplicates |
| Exploratory data analysis | Class distribution, numerical and categorical features, correlation heatmap |
| Preprocessing baseline | Imputation, scaling and one-hot encoding inside a scikit-learn `Pipeline` |
| Model | Logistic Regression baseline, later tuned with grid search |
| Evaluation | Accuracy, precision, recall, F1, confusion matrix, 5-fold cross-validation, 7-split stability check |
| Team work | Shared pipeline, statistics, Streamlit app, tests and report (all four members) |

The work has two stages:
- **Stage 1, Week 1 baseline:** the original notebook, built on all raw features.
- **Stage 2, final integrated work:** the same data foundation inside the shared leakage-aware pipeline, with two experiments and the app.

---

## 2. Stage 1: Week 1 work

### 2.1 Objectives

- Load the dataset and check dimensions, column names and data types
- Find missing values and duplicate records
- Perform EDA and analyse the class distribution
- Separate input features from the target
- Split into training and testing sets
- Build a preprocessing pipeline for numerical and categorical features
- Train and evaluate a Logistic Regression baseline
- Run stratified cross-validation on the training data

### 2.2 Dataset loading and inspection

| Property | Result |
|---|---|
| Dataset | Dhaka Obesity Dataset |
| Original rows | 2,182 |
| Columns | 17 (16 predictors + target) |
| Target variable | `Obesity level` |
| Missing values | 0 |
| Duplicate records | 25 |
| Rows after duplicate removal | **2,157** |

### 2.3 Data quality assessment

- **Missing values:** checked in all columns, none found.
- **Duplicates:** 25 exact duplicates removed (first occurrence kept), because identical rows in both train and test would inflate scores.
- **Preparation:** identified numerical and categorical features and separated `X` from `y`.

### 2.4 Exploratory data analysis

| Analysis | Purpose |
|---|---|
| Target distribution | Records per obesity class |
| Numerical features | Ranges, variability and patterns |
| Categorical features | Category frequencies |
| Correlation heatmap | Relationships between numerical features |

Charts produced: obesity level distribution, numerical feature distributions, categorical feature distributions and a correlation heatmap.

Key facts from the cleaned data (2,157 records):

| Item | Value |
|---|---|
| Mean age | 26.8 years (SD 8.4, range 15–75) |
| Women | 42% |
| Mean BMI | 28.2 (SD 8.5, range 11.7–54.5) |
| Largest class | Normal weight, 529 records (24.5%) |
| Smallest class | Obesity Type III, 250 records (11.6%) |
| Imbalance ratio | about 2.1 : 1 |

| Class | Records |
|---|---|
| Insufficient | 359 |
| Normal | 529 |
| Overweight | 419 |
| Obesity I | 317 |
| Obesity II | 283 |
| Obesity III | 250 |

Because the classes are moderately imbalanced, the project uses **stratified splits** and **macro-averaged metrics**.

### 2.5 Train-test split

| Parameter | Value |
|---|---|
| Training set | 80% (1,725 samples) |
| Testing set | 20% (432 samples) |
| Random state | 42 |
| Method | Stratified split |

### 2.6 Preprocessing pipeline

A `ColumnTransformer` inside a `Pipeline`, fitted on training data only (and on the training part of every cross-validation fold):

| Feature type | Steps |
|---|---|
| Numerical | Median imputation, then `StandardScaler` (`z = (x − mean_train) / std_train`) |
| Categorical | Most-frequent imputation, then one-hot encoding with `handle_unknown="ignore"` |

Benefits: consistent preprocessing, no leakage from validation or test rows, reproducible, and reusable for other algorithms.

### 2.7 Week 1 Logistic Regression baseline

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Maximum iterations | 3,000 |
| Random state | 42 |
| Task | Multiclass classification |
| Evaluation | Hold-out test and cross-validation |

Metrics: accuracy, weighted precision, weighted recall, weighted F1, classification report and confusion matrix.

### 2.8 Week 1 results

| Metric | Hold-out test | 5-fold CV mean | CV std. dev. |
|---|---|---|---|
| Accuracy | 88.19% | 89.86% | 3.36% |
| Weighted precision | 88.26% | 89.92% | 3.39% |
| Weighted recall | 88.19% | 89.86% | 3.36% |
| Weighted F1 | 88.17% | 89.83% | 3.36% |

> **Important:** the Week 1 notebook used all raw features including height and weight. Because the label is a direct function of BMI (weight ÷ height²), this baseline contained **target leakage**, so these numbers are **not** lifestyle-based prediction skill. The final report quotes 88.6% for this notebook, so check the exact figure against your saved notebook output.

---

## 3. Stage 2: Final integrated work

The group found that the label is a deterministic function of BMI: applying the WHO cut-offs to weight ÷ height² reproduces all 2,157 labels with zero mismatches. The team therefore ran two strictly separate experiments:

| Experiment | Features | Purpose |
|---|---|---|
| **A: BMI-inclusive** | 16 predictors + BMI (17 features) | Deliberately leaky upper bound |
| **B: Lifestyle-only** | 14 predictors (no height, weight, BMI) | Honest performance |

### 3.1 Tuned Logistic Regression

- **Search:** grid search with 5-fold stratified cross-validation on the training split, scored by macro-F1
- **Space:** `C` from 0.01 to 100 and class weight (none or balanced), 10 combinations

| Experiment | Selected settings |
|---|---|
| A: with BMI | `C = 100`, no class weight |
| B: lifestyle only | `C = 1`, no class weight |

### 3.2 Final results (432 held-out test records)

| Experiment | Accuracy | Macro-F1 | CV macro-F1 |
|---|---|---|---|
| A: BMI-inclusive (leaky) | 94.7% | 0.946 | 0.955 ± 0.015 |
| B: lifestyle-only (honest) | 62.3% | 0.632 | 0.614 ± 0.021 |

- Removing height, weight and BMI costs about **32 points** of accuracy, which shows how much apparent skill came from leakage.
- Over **7 stratified splits** (Experiment B): accuracy **60.8 ± 1.8%**, macro-F1 0.623 ± 0.016. It ranked below both SVM and Random Forest on all 7 splits, about 3.4 points behind the SVM.
- Fit time is **0.06 s** and the coefficients are easy to read, so it is a good transparent baseline.

### 3.3 Week 1 vs final results

| Stage | Features | Accuracy |
|---|---|---|
| Week 1 notebook | All raw features, leaky | 88.19% |
| Final, Experiment A | With BMI, leaky | 94.7% |
| Final, Experiment B | Lifestyle only, honest | **62.3%** |

The numbers differ because of different features, tuning and row handling, so do not compare them directly. Experiment B is the honest result.

---

## 4. Contribution to the Streamlit app

The app was built by all four members together. My part in it:

- The Logistic Regression model is one of the five voters in the **council of models**, labelled **Hasnat (Person 1)** in the app.
- The **Team & Contributions** page card reads: *Data foundation and the Logistic Regression baseline*.
- The preprocessing pipeline from the baseline is shared with the app, so incomplete input is handled safely.
- <!-- ADD HERE: any specific app page, feature or tests you personally built -->

---

## 5. Tools and technologies

| Tool | Purpose |
|---|---|
| Python | Main language |
| Pandas, NumPy | Data loading, manipulation, numerical operations |
| Matplotlib, Seaborn | Visualization |
| Scikit-learn | Preprocessing, model training, evaluation |
| Jupyter Notebook | Interactive development |
| Git, GitHub | Version control and collaboration |

## 6. Deliverables

- [x] Dataset loading, inspection and data quality assessment
- [x] Missing value and duplicate analysis
- [x] EDA visualizations
- [x] Numerical and categorical feature identification
- [x] Train-test splitting strategy
- [x] Preprocessing pipeline
- [x] Logistic Regression baseline, classification report and confusion matrix
- [x] Stratified 5-fold cross-validation
- [x] Tuned model, results over 7 splits and contribution to the shared app
- [x] Saved notebooks and output files

---

## 7. Folder contents and how to run

> Adjust to match your real files.

```
hasnat/
├── model.py              # Logistic Regression definition and search space
├── notebooks/            # corrected notebooks
├── original/             # original Week 1 submission (untouched)
├── artifacts/            # trained pipelines
├── results/              # metrics, confusion matrices
└── README.md
```

```bash
pip install -r requirements.txt
python -m shared.train --model logistic_regression   # replace with your real command
pytest tests/
```

## 8. Limitations

- Results come from one split of 432 test records, so confidence intervals are wide (about ±4.5 points).
- The dataset's sampling frame is undocumented, and the sample is young (mean age 26.8) and self-reported.
- Labels use WHO BMI cut-offs. Asian populations are often graded with lower thresholds.
- Predicting the BMI category is not predicting disease.

## 9. Conclusion

This work prepared the data foundation of the project: dataset inspection, quality checks, EDA, a leakage-safe preprocessing pipeline and the Logistic Regression baseline. That baseline became the reference point for the other models, and its pipeline is used by the whole team and the app.

## 10. Disclaimer

This project is for academic research and educational purposes. The model's predictions should not be interpreted as medical diagnoses or as a substitute for professional medical advice.
