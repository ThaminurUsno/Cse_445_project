# Hasnat (Person 1) - Data foundation and the Logistic Regression baseline

**Models in this folder:** Logistic Regression

## Assigned work
- Dataset inspection
- Exploratory data analysis
- Data preparation
- Logistic Regression baseline
- Model evaluation

## What was actually submitted
- Loaded the dataset and checked shape, column names and that the target is exactly 'Obesity level'
- Plotted the class distribution and a correlation heatmap of the numeric features
- Separated numeric and categorical features; stratified 80/20 split (random_state=42)
- Built a ColumnTransformer + Pipeline (imputation, scaling, one-hot encoding) with Logistic Regression
- Evaluated with accuracy, precision, recall and F1 (weighted), confusion matrix and classification report
- Ran stratified cross-validation and saved the pipeline and metrics

## What was added during integration
- Replaced the hard-coded C:\Users\Admin path so the notebook runs from the project
- Duplicates (25) are now removed so Hasnat's rows match everyone else's (2,157 instead of 2,182)
- Added macro-averaged metrics and hyper-parameter tuning (C, class_weight) with 5-fold stratified CV on training data only
- Model re-trained in both experiments (BMI-inclusive and lifestyle-only) and given permutation importance

## Results

Own notebook (member's own split and features - **not comparable** with the table below):

| Setup | Result |
|---|---|
| All 16 features, 2,182 rows (duplicates kept), no tuning | Accuracy 0.8856 (weighted F1 0.8849) |

Shared pipeline (same 2,157 cleaned rows, same 1,725 / 432 split, same preprocessing and CV for every model):

| Model | Experiment | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) | CV F1 (macro) | Rank (macro F1) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | BMI-inclusive | 0.9468 | 0.9442 | 0.9474 | 0.9458 | 0.9468 | 0.9546 | 3 of 5 |
| Logistic Regression | Lifestyle-only | 0.6227 | 0.6236 | 0.6491 | 0.6324 | 0.6108 | 0.6142 | 4 of 5 |

Selected hyper-parameters (5-fold stratified CV, training data only):
- BMI-inclusive, Logistic Regression: `{'C': 100, 'class_weight': None}`
- Lifestyle-only, Logistic Regression: `{'C': 1, 'class_weight': None}`

Most influential features:
- Logistic Regression (lifestyle-only), top 3 by permutation importance: High caloric food consumption (0.103), Between-meal food consumption frequency (0.082), Vegetable consumption frequency (0.073)

## Folder contents
```
team/hasnat_logistic_regression/
📄 README.md
📄 __init__.py
📄 model.py
📁 models
📁 models/bmi_inclusive
📁 models/lifestyle_only
📁 notebooks
📄 notebooks/person1_hasnat.ipynb
📁 original_submission
📄 original_submission/Obesity-Level.ipynb
📁 original_submission/outputs
📁 results
📁 results/bmi_inclusive
📁 results/lifestyle_only
📄 train.py
```
- `model.py` - the model and its search space (the only thing that differs between members)
- `train.py` - trains just this member's model(s); results go to `models/` and `results/`
- `notebooks/` - corrected copies of the notebook(s), runnable from this folder
- `original_submission/` - files exactly as submitted in the zip (not edited)

## Run
```bat
python -m team.hasnat_logistic_regression.train
```
(Run from the project root. `python -m src.train_models --aggregate-only` then refreshes the team-wide comparison.)
