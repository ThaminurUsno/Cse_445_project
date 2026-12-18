# Obesity Level Detector

**A Comparative Study of Anthropometric, Demographic, and Lifestyle Features in the Dhaka Obesity Dataset**

CSE 445 – Machine Learning · Section 7 · Group 11
North South University, Dhaka, Bangladesh

---

## Table of Contents

1. [Overview](#1-overview)
2. [Research Questions](#2-research-questions)
3. [Dataset](#3-dataset)
4. [Methodology](#4-methodology)
5. [Results](#5-results)
6. [Streamlit Application](#6-streamlit-application)
7. [Team and Contributions](#7-team-and-contributions)
8. [Repository Structure](#8-repository-structure)
9. [How to Run](#9-how-to-run)
10. [Limitations and Ethics](#10-limitations-and-ethics)
11. [Future Work](#11-future-work)
12. [Statement on AI Assistance](#12-statement-on-ai-assistance)
13. [References](#13-references)
14. [Disclaimer](#14-disclaimer)

---

## 1. Overview

Obesity is graded from **body mass index (BMI)**, which is simply weight divided by height squared. If height and weight are given to a classifier as input features, the model is not learning weight status from behaviour. It is approximating a ratio and five thresholds. This is **target leakage**, and the reported accuracy says little about what a model can do when only genuine risk factors are known.

This project compares five classical classifiers on the Dhaka Obesity Dataset under one **leakage-aware** protocol:

- **Models:** Logistic Regression, Decision Tree, Random Forest, Extra Trees, SVM (RBF kernel)
- **Same data and setup for every model:** one cleaned dataset, one stratified 80/20 split, one scikit-learn preprocessing pipeline, 5-fold stratified cross-validation on the training data only
- **Two experiments kept strictly apart:** one with BMI-related features (leaky) and one with lifestyle features only (honest)

### Key findings

| Finding | Value |
|---|---|
| Best accuracy with height, weight and BMI (decision tree) | **99.8%** |
| Best accuracy without them (SVM) | **65.5%** (95% CI 61.1–70.1%), macro-F1 0.672 |
| Models that lead consistently over 7 splits | SVM and Random Forest (about 64.2% and 64.0%) |
| Logistic Regression compared with the leaders | about 3 points lower |
| Errors that fall into a neighbouring class | about two thirds |
| Most important behaviours | High-calorie food, between-meal eating, meals per day, vegetable intake |

> **BMI-based accuracy figures should never be reported without a leakage-free counterpart.**

---

## 2. Research Questions

| # | Question |
|---|---|
| RQ1 | How much of the apparent accuracy of obesity-level classifiers comes from leakage through height and weight? |
| RQ2 | Without these variables, how well can five classical classifiers separate six obesity levels using age, gender and lifestyle answers, and are the differences between them statistically meaningful? |
| RQ3 | Which behaviours drive the predictions, and where do the models go wrong? |

---

## 3. Dataset

| Property | Value |
|---|---|
| Name | Dhaka Obesity Dataset |
| Raw size | 2,182 records, 17 columns (16 predictors + target `Obesity level`) |
| Duplicates | 25 exact duplicates, removed (first occurrence kept) |
| Cleaned size | **2,157 records** |
| Missing values | None |
| Mean age | 26.8 years (SD 8.4, range 15–75) |
| Women | 42% |
| Mean BMI | 28.2 (SD 8.5, range 11.7–54.5) |

The questionnaire follows the design of the Colombia–Peru–Mexico obesity dataset. The collection protocol and sampling frame are not documented, so all conclusions are specific to this sample.

### Predictors

| Feature | Type | Values |
|---|---|---|
| Gender | Categorical | 2 levels |
| Age | Numeric | 15–75 years |
| Height (m) | Numeric | 1.22–1.88 |
| Weight (kg) | Numeric | 35–150 |
| Family history of overweight | Categorical | 2 levels |
| High-calorie food | Categorical | 2 levels |
| Vegetable frequency | Categorical | 3 levels |
| Main meals per day | Categorical | 3 levels |
| Between-meal food | Categorical | 4 levels |
| Smoking | Categorical | 2 levels |
| Alcohol | Categorical | 4 levels |
| Water intake | Categorical | 3 levels |
| Calorie monitoring | Categorical | 2 levels |
| Physical exercise | Categorical | 5 levels |
| Device use per day | Categorical | 3 levels |
| Transport mode | Categorical | 5 levels |

### Class distribution

| Class | Records | Share |
|---|---|---|
| Insufficient weight | 359 | 16.6% |
| Normal weight | 529 | 24.5% |
| Overweight | 419 | 19.4% |
| Obesity Type I | 317 | 14.7% |
| Obesity Type II | 283 | 13.1% |
| Obesity Type III | 250 | 11.6% |

The classes are moderately imbalanced (about 2.1 : 1), so the project uses stratified sampling and macro-averaged metrics.

### The label is a function of BMI

```
BMI = weight (kg) / height (m)²

Insufficient   BMI < 18.5
Normal         18.5 ≤ BMI < 25
Overweight     25 ≤ BMI < 30
Obesity I      30 ≤ BMI < 35
Obesity II     35 ≤ BMI < 40
Obesity III    BMI ≥ 40
```

Applying this rule to the cleaned data reproduces **all 2,157 labels with zero mismatches**. An independent check on unrounded BMI found 99.9% agreement, the rest being boundary cases. The target is therefore a deterministic function of two predictors.

---

## 4. Methodology

### 4.1 Workflow

```
Dhaka Obesity CSV (2,182 × 17)
        │
        ▼
Validate and clean  (−25 duplicates → 2,157 records)
        │
        ▼
Derive BMI
        │
        ▼
Stratified 80/20 split  (seed 42: 1,725 train | 432 test)
        │
        ▼
Experiment A / Experiment B
        │
        ▼
Shared scikit-learn Pipeline (fitted on training data only)
  ColumnTransformer → Estimator (LR · DT · RF · ET · SVM)
        │
        ▼
5-fold stratified CV search (macro-F1), training split only
        │
        ▼
Held-out test evaluation (once per model)
  accuracy · P/R/F1 · confusion matrix · bootstrap CI · McNemar · permutation importance
        │
        ▼
Streamlit app: prediction · council · arena
```

### 4.2 Two experiments

| Experiment | Features | Purpose |
|---|---|---|
| **A: BMI-inclusive** | 16 predictors + derived BMI (17 features) | Deliberately leaky. Serves as an upper bound and a demonstration, not a deployable model |
| **B: Lifestyle-only** | 14 predictors (height, weight and BMI removed) | Honest performance. The model that matters |

The two experiments are trained, evaluated and reported separately. Their results are never pooled.

### 4.3 Data partitioning

- One stratified hold-out split (80/20, `random_state=42`): **1,725 training** and **432 test** records
- The same row indices are used by every model and both experiments (verified by an automated test)
- The test set is touched exactly once per model, after all choices are fixed

### 4.4 Leakage-free preprocessing

A `ColumnTransformer` inside a `Pipeline`, so training statistics are re-estimated in every cross-validation fold and never see validation or test rows:

| Feature type | Steps |
|---|---|
| Numeric | Median imputation, then standardisation (`z = (x − mean_train) / std_train`) |
| Categorical | Most-frequent imputation, then one-hot encoding (unseen categories ignored) |

### 4.5 Models and tuning

Selection uses the mean macro-F1 over five stratified folds of the training split. Small spaces use exhaustive grid search. The two ensembles use random search with ten draws. The winning configuration is refitted on the full training split.

| Model | Search | Selected (Exp. A) | Selected (Exp. B) |
|---|---|---|---|
| Logistic Regression | Grid (10) | C=100, no class weight | C=1, no class weight |
| Decision Tree | Grid (80) | gini, depth=none, leaf=1 | gini, depth=8, leaf=1 |
| Random Forest | Random (10) | n=500, leaf=2, sqrt, depth=20, balanced | n=300, leaf=2, sqrt, depth=none |
| Extra Trees | Random (10) | n=200, leaf=1, log2, depth=20 | n=300, leaf=2, sqrt, depth=none |
| SVM (RBF) | Grid (18) | C=100, balanced, gamma=0.01 | C=1, no class weight, gamma=scale |

### 4.6 Evaluation and statistics

- **Metrics:** accuracy, macro precision, macro recall, macro-F1 (headline metric) and weighted F1
- **Confidence intervals:** 95% percentile bootstrap (2,000 resamples of the test records)
- **Model comparison:** exact McNemar test on paired correctness, with Holm correction for the ten pairwise tests
- **Feature importance:** permutation importance on the test set (macro-F1 drop, 5 repeats), normalised per model
- **Stability check:** the complete protocol of Experiment B, tuning included, repeated on 6 further stratified splits (seeds 1–6), so 7 runs together with the primary split

---

## 5. Results

### 5.1 Test-set results (432 held-out records)

| Model | Exp. A accuracy | Exp. A macro-F1 | Exp. B accuracy | Exp. B macro-F1 | Exp. B CV macro-F1 | Fit time (s) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.947 | 0.946 | 0.623 | 0.632 | 0.614 ± 0.021 | 0.06 |
| Decision Tree | **0.998** | **0.998** | 0.560 | 0.571 | 0.613 ± 0.023 | 0.02 |
| Random Forest | 0.961 | 0.960 | 0.641 | 0.655 | 0.654 ± 0.011 | 0.43 |
| Extra Trees | 0.817 | 0.815 | 0.618 | 0.633 | 0.644 ± 0.023 | 0.49 |
| SVM (RBF) | 0.935 | 0.938 | **0.655** | **0.672** | 0.659 ± 0.026 | 0.43 |

### 5.2 Experiment A: what leakage looks like

- With BMI available, the decision tree reaches **99.8%** accuracy and makes **1 error in 432** predictions. Its permutation importance assigns 100% to BMI alone.
- The label is a step function of one feature, which an axis-aligned tree represents exactly. Smooth models (LR, SVM) and random-threshold models (ET) only approximate the cut-offs.
- Experiment A measures how well an algorithm reproduces the BMI rule, not obesity prediction. The apparent skill of 99.8% shrinks to at most 65.5% once the leaking variables are removed (**RQ1**).

### 5.3 Experiment B: honest performance

- The SVM is nominally best: **65.5% accuracy** (95% CI 61.1–70.1%), **macro-F1 0.672** (CI 0.627–0.714).
- Intervals are wide (about ±4.5 points) because only 432 records are tested.
- **McNemar tests (Holm-corrected):** no pair among SVM, RF, ET and LR differs significantly (adjusted p ≥ 0.41). The decision tree is significantly worse than RF (p < 0.001), SVM (p < 0.001) and ET (p = 0.042), and borderline against LR (p = 0.070).
- Cross-validated macro-F1 on the training split agrees with the test scores, so there is no sign of over-fitting to the held-out split.

### 5.4 Stability across 7 splits (Experiment B)

| Model | Accuracy | Macro-F1 | Ranked 1st |
|---|---|---|---|
| Logistic Regression | 60.8 ± 1.8 | 0.623 ± 0.016 | 0 / 7 |
| Decision Tree | 56.9 ± 1.9 | 0.587 ± 0.020 | 0 / 7 |
| Random Forest | 64.0 ± 0.9 | 0.657 ± 0.007 | 3 / 7 |
| Extra Trees | 63.2 ± 1.0 | 0.649 ± 0.012 | 1 / 7 |
| SVM (RBF) | **64.2 ± 0.9** | **0.661 ± 0.012** | 3 / 7 |

The ordering is **SVM ≈ RF > ET > LR > DT**. Logistic Regression is below both SVM and Random Forest on all 7 splits (mean gap to the SVM about 3.4 points). The single-split tests were simply under-powered to separate LR from the leaders. The splits overlap, so the standard deviations are indicative, not formal standard errors.

**Practical choice:** Random Forest or SVM when accuracy matters. Logistic Regression (0.06 s fit, interpretable coefficients) when transparency matters more than about three points of accuracy.

### 5.5 Per-class behaviour (Experiment B, F1 score)

| Class | LR | DT | RF | ET | SVM |
|---|---|---|---|---|---|
| Insufficient | 0.85 | 0.84 | 0.88 | 0.88 | 0.87 |
| Normal | 0.56 | 0.45 | 0.57 | 0.55 | 0.56 |
| Overweight | 0.37 | 0.37 | 0.41 | 0.39 | 0.47 |
| Obesity I | 0.50 | 0.43 | 0.56 | 0.53 | 0.56 |
| Obesity II | 0.75 | 0.62 | 0.73 | 0.69 | 0.78 |
| Obesity III | 0.76 | 0.72 | 0.77 | 0.77 | 0.79 |

The extreme classes are easiest, and the central classes are hardest.

### 5.6 Error structure (SVM, Experiment B)

Confusion matrix (rows = actual, columns = predicted):

| | Ins. | Nor. | Ovr. | Ob I | Ob II | Ob III |
|---|---|---|---|---|---|---|
| **Ins.** | 65 | 3 | 2 | 1 | 1 | 0 |
| **Nor.** | 10 | 63 | 20 | 10 | 1 | 2 |
| **Ovr.** | 2 | 37 | 35 | 8 | 2 | 0 |
| **Ob I** | 0 | 11 | 9 | 34 | 2 | 7 |
| **Ob II** | 0 | 4 | 0 | 3 | 43 | 7 |
| **Ob III** | 0 | 1 | 0 | 2 | 4 | 43 |

- Of the SVM's 149 errors, **69%** land in an adjacent class (65–70% for the other models). For example, 37 overweight people are labelled normal and 20 normal-weight people overweight.
- A plausible reason is that behaviour separating a very thin or severely obese person from the median respondent is much clearer than behaviour separating BMI 24.9 from 25.1. The cut-offs are conventions, not boundaries in lifestyle.

### 5.7 What drives the predictions (RQ3)

Mean normalised permutation importance across the five models (Experiment B):

| Feature | Share of total importance |
|---|---|
| High-calorie food consumption | 21% |
| Between-meal eating | 18% |
| Main meals per day | 14% |
| Vegetable intake | 11% |
| Then: family history of overweight, physical exercise, transport mode, age | remaining share |

These are associations in one sample, not causal effects, and correlated features split their importance.

### 5.8 Do the models agree?

- **Experiment B:** all five classifiers are correct on only 188 of 432 records (44%), all five are wrong on 98 (23%), and the remaining third are split decisions. These are natural candidates for the app's low-agreement warning.
- **Experiment A:** all five are right on 336 records (78%) and wrong on only 1.

### 5.9 Original individual notebooks

The members' original notebooks reported 88.6% (LR), 88.9% (RF) and 92.4% (SVM) on all 16 raw features. These came from different row sets (two retained the 25 duplicates) and different splits, so they cannot be compared with the tables above. They do show that leakage persists even when BMI is not engineered explicitly, because raw height and weight let the models approximate it.

---

## 6. Streamlit Application

The trained pipelines are served by a **seven-page Streamlit app** with Plotly graphics.

| Page | Purpose |
|---|---|
| Dashboard | Overview of the project and results |
| Team contributions | Per-member summaries and models coloured by builder |
| Prediction | Enter answers and get a predicted obesity level |
| Model arena | Leaderboard, head-to-head, class champions, agreement, importance |
| Model comparison | Detailed comparison of the five models |
| Data analytics | Exploratory analysis of the dataset |
| Project background | Context, method and limits |

### Key features

- **Schema fidelity:** input forms are generated from the real data, values are validated against plausibility limits, and features are passed to the model in the exact training order
- **Leakage visibility:** an experiment selector with a coloured banner shows whether a model can see height and weight
- **Council of models:** the same validated input is scored by all five classifiers. The app shows each vote with its builder, the majority decision, the agreement level and the averaged probabilities, and warns when the council is split
- **What-if explorer:** one input is varied over its valid range and the predicted class probabilities are plotted (model behaviour, not causal effects)
- **Safeguards:** disclaimers state the tool is educational and not a diagnostic device, no inputs are stored, and results can be exported as CSV
- **Quality assurance:** **100 automated tests** cover schema and split identity, reproduction of stored accuracies after model reloading, input validation, fuzzing with random valid inputs (25 inputs × 5 models × 2 experiments), per-owner artefact placement and every page of the interface

<!-- Optional: add screenshots, for example:
![Team and Contributions page](docs/images/team_page.png)
![Council of models](docs/images/council.png)
-->

---

## 7. Team and Contributions

| Member | ID | Model | Contribution |
|---|---|---|---|
| Sayed Md. Nurul Hasnat | 2111507042 | Logistic Regression | Data inspection, exploratory analysis, preprocessing baseline, evaluation |
| Thaminur Gossan | 2022192642 | Decision Tree | Data audit, BMI–label discovery, two-experiment design, complementary models; the decision tree was completed during integration |
| Sk. Ilham Bin Rahman | 2323045642 | Random Forest, Extra Trees | Ensembles, tuning, permutation importance, SHAP analysis |
| Nahia Nashita Hia | 2211502042 | SVM (RBF) | Kernel SVM and its grid search |
| **All four members** | – | – | Shared pipeline, statistics, Streamlit application, tests and the report |

### Member summaries

- **Hasnat (Logistic Regression):** loaded and inspected the dataset, found the 25 duplicates, performed the EDA, built the preprocessing baseline and the Logistic Regression model. In Experiment B it reaches 62.3% accuracy (macro-F1 0.632), is fast and interpretable, and serves as the transparent reference model. See [`hasnat/README.md`](hasnat/README.md).
- **Gossan (Decision Tree):** audited the data, discovered that the label is a deterministic function of BMI, and designed the two-experiment setup. The decision tree gets 99.8% with BMI and 56.0% without.
- **Ilham (Random Forest and Extra Trees):** built and tuned the two ensembles and ran the permutation importance. Random Forest reaches 64.1% in Experiment B and co-leads over 7 splits.
- **Nahia (SVM):** built the RBF kernel SVM and its grid search. It is the best lifestyle-only model at 65.5% accuracy and macro-F1 0.672.

### Shared work and the app

The shared pipeline, statistics, Streamlit app, tests and this report were done by all four members. In the app, each member's model is one voter in the council, labelled with its builder.

<!-- ADD HERE if you want: which member built which app page, feature or tests -->

---

## 8. Repository Structure

> Adjust the names below to match your actual repository.

```
.
├── app/                    # Streamlit application (shared)
├── shared/                 # data handling, training, evaluation, statistics (shared)
├── hasnat/                 # Logistic Regression: model, search space, notebooks, results
├── gossan/                 # Decision Tree
├── ilham/                  # Random Forest and Extra Trees
├── nahia/                  # SVM (RBF)
├── data/                   # Dhaka Obesity Dataset
├── tests/                  # 100 automated tests
├── docs/                   # report, slides, screenshots
├── requirements.txt
└── README.md
```

Each member's folder holds the model definition and search space, corrected notebooks, the untouched original submission, trained pipelines and results. A shared module performs data handling, training, evaluation and statistics for every member. This gives identical conditions for all models and keeps every contribution traceable.

---

## 9. How to Run

### Requirements

- Python 3.12
- scikit-learn 1.9.1, pandas, NumPy, Matplotlib, Plotly, Streamlit

### Setup

```bash
# 1. Clone the repository
git clone <your-repository-url>
cd <repository-folder>

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the app

```bash
streamlit run app/Home.py       # replace with your main app file
```

### Run the tests

```bash
pytest
```

All random seeds are fixed, so results are reproducible.

---

## 10. Limitations and Ethics

**Statistical**
- The primary results rest on one stratified split with 432 test records, so intervals are wide. The six extra splits help, but their test sets overlap, and nested cross-validation would be more rigorous.
- Ensemble hyper-parameters were searched with only ten random draws to keep training cheap.

**Data**
- The sampling frame is undocumented, the sample is young (mean age 26.8), and answers are self-reported.
- Labels use WHO BMI cut-offs. Asian populations are often graded with lower thresholds (for example overweight from 23 kg/m²), so labels and conclusions might differ under those definitions.

**Construct**
- BMI is an imperfect indicator of adiposity and health, so predicting the BMI category is not predicting disease.

**Interpretation**
- Permutation importance reflects association, not causation.
- The SVM's probabilities are post-hoc (Platt) calibrated and may occasionally disagree with its predicted label, which the app flags.

**Ethics**
- The tool must **not** be used for diagnosis. Wrong labels for individuals could cause worry or false reassurance, so the interface carries disclaimers, shows uncertainty and agreement, and stores no personal data.

---

## 11. Future Work

- Collect additional behavioural and clinical variables (sleep, waist circumference, diet quality)
- Evaluate ordinal and cost-sensitive learning that uses the class order
- Repeated nested cross-validation and external validation on a second population
- Probability calibration
- Richer explanations such as SHAP values
- Document the dataset's provenance for a more reliable assessment of generalisability

---

## 12. Statement on AI Assistance

Generative AI (Claude) was used for code integration, test generation and language editing of the report. All numerical results were produced by executing the code in this repository, and the authors reviewed the results and text.

---

## 13. References

1. World Health Organization, *Obesity: Preventing and managing the global epidemic*, WHO Technical Report Series 894, 2000.
2. F. Mendoza Palechor and A. De la Hoz Manotas, "Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico," *Data in Brief*, vol. 25, 2019.
3. S. Kaufman, S. Rosset, C. Perlich and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM TKDD*, vol. 6, no. 4, 2012.
4. L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, 2001.
5. C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, 1995.
6. P. Geurts, D. Ernst and L. Wehenkel, "Extremely randomized trees," *Machine Learning*, vol. 63, no. 1, 2006.
7. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, 2011.

The full reference list is in the project report.

---

## 14. Disclaimer

This project is intended for academic research and educational purposes. The model's predictions should not be interpreted as medical diagnoses or as a substitute for professional medical advice.
