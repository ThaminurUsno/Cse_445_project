# Obesity Level Detector: Random Forest & Extra Trees (Person 3)

**CSE 445 – Machine Learning · Section 7 · Group 11 · North South University**
**Author:** Sk. Ilham Bin Rahman · **Role:** ensemble models (Random Forest, Extra Trees)

This branch holds my part of the team project *Obesity Level Detector*: predicting a person's obesity level (6 classes, from *Insufficient Weight* to *Obesity Type III*) from eating habits, physical activity and lifestyle. I built, tuned and explained the two tree-ensemble models and saved the final model for the team's Streamlit app.

## Dataset

**Dhaka Obesity: Dataset based on Eating Behavior and Physical Conditions** – [Mendeley Data](https://data.mendeley.com/datasets/vhnks4n4h7)

- 2,182 records, 17 columns; 2,157 after removing 25 duplicate rows; no missing values
- Target: `Obesity level` (Insufficient_Weight, Normal_Weight, Overweight, Obesity_Type_I, Obesity_Type_II, Obesity_Type_III)

**Target leakage:** the obesity level is defined from BMI (weight ÷ height²), so a model that sees height and weight can almost calculate the answer. Every model is therefore trained twice: with **all features**, and with **habits only** (height and weight removed). The habits-only result is the honest answer to the research question.

## My Work, Week by Week

| Week | Notebook | What I did |
|---|---|---|
| 1 | `ensemble_models.ipynb` | Data checks, leakage check, Random Forest and Extra Trees baselines, confusion matrices, 5-fold CV, first feature-importance chart |
| 2 | `person3_week2_tuning_explainability.ipynb` | Hyper-parameter tuning (randomized search, 5-fold stratified CV, macro-F1), error analysis, permutation importance, SHAP |
| 3 | `person3_week3_final_model.ipynb` | Final tuned Random Forest, saved models for the web app, `predict_obesity` function and checks |

**Shared setup (same for all team members):** 80/20 stratified split with `random_state = 42`, preprocessing inside a scikit-learn `Pipeline` fitted on training data only, macro-F1 as the main metric.

## Results

### My notebooks (test set, 432 records, macro-F1)

| Model | All features | Habits only |
|---|---|---|
| Random Forest (default, Week 1) | 0.808 | 0.646 |
| Extra Trees (default, Week 1) | 0.715 | 0.613 |
| **Random Forest (tuned, Week 2)** | **0.887** | **0.651** |
| Extra Trees (tuned, Week 2) | 0.811 | 0.635 |

### Final team report (shared pipeline for all five models)

The final report re-ran every member's model in one shared pipeline, so these are the numbers used for the team comparison. Experiment A also includes a derived BMI feature, which is why its scores are higher than in my notebooks.

| Model | Exp. A accuracy (with height, weight, BMI) | Exp. B accuracy (lifestyle only) | Exp. B macro-F1 | 7 splits (Exp. B) | Ranked 1st |
|---|---|---|---|---|---|
| Random Forest | 96.1% | 64.1% | 0.655 | 64.0 ± 0.9% | 3 / 7 |
| Extra Trees | 81.7% | 61.8% | 0.633 | 63.2 ± 1.0% | 1 / 7 |

## Key Findings

- **Random Forest beat Extra Trees** in every comparison and co-leads with the SVM across 7 data splits (64.0% vs 64.2%, a statistical tie).
- **Leakage is large:** with height and weight, accuracy is far higher, because the label is just BMI. Extra Trees reached only 81.7% there, because their random split points blur the exact BMI cut-offs.
- **Tuning** helped a lot with all features (CV macro-F1 0.825 → 0.916) but only a little with habits only (0.645 → 0.653). Habits alone seem to reach a ceiling of about 0.65.
- **Most important habits** (permutation importance): high-calorie food, snacking between meals, number of main meals, and vegetable intake, followed by family history, exercise, transport and age.
- **SHAP** for the Random Forest agrees: eating high-calorie food and doing no exercise push predictions toward Obesity Type III.
- **Most errors happen between neighbouring classes**, especially Normal Weight and Overweight.
- These are associations in one sample, not causes.

## Saved Models

| File | Features | Use |
|---|---|---|
| `models/rf_all_features.joblib` | All 16 features | Most accurate; needs height and weight |
| `models/rf_habits_only.joblib` | 14 habit and demographic features | Answers the research question |

Each file is a complete pipeline (preprocessing + model), so it takes raw answers such as `"Yes"` or `"Sometimes"`:

```python
import joblib
import pandas as pd

pipe = joblib.load("models/rf_habits_only.joblib")
person = {
    "Gender": "Male", "Age": 22,
    "Family history of overweight": "No",
    "High caloric food consumption": "No",
    "Vegetable consumption frequency": "Always",
    "Daily main meals frequency": "Three",
    "Between-meal food consumption frequency": "Sometimes",
    "Smoking": "No", "Alcohol intake": "I do not drink",
    "Daily water intake": "More than 2 L", "Monitor calories": "Yes",
    "Physical exercise": "I do not have",
    "Daily device usage duration": "More than 5 hours",
    "Mode of transportation": "Walking",
}
row = pd.DataFrame([person])[list(pipe.feature_names_in_)]
print(pipe.predict(row)[0])
```

The full `predict_obesity` function, with class probabilities and the list of allowed answers for every question, is in section 6 of `person3_week3_final_model.ipynb`. Load the models with the same scikit-learn version they were saved with.

## How to Run

1. Put `Dhaka Obesity.csv` in a `data/` folder and the notebooks in a `notebooks/` folder next to it.
2. Create an environment and install the libraries:
   ```
   python3 -m venv .venv
   .venv/bin/python -m pip install pandas scikit-learn matplotlib shap joblib ipykernel
   ```
3. Open the notebooks in VS Code or Jupyter, select the `.venv` kernel, and **Run All**, in order: Week 1, Week 2, Week 3. Week 3 creates the `models/` folder.

## Team

| Member | Model |
|---|---|
| Sayed Md. Nurul Hasnat | Logistic Regression |
| Thaminur Hossan | Decision Tree |
| **Sk. Ilham Bin Rahman** | **Random Forest, Extra Trees** |
| Nahia Nashita Hia | SVM (RBF) |

The shared pipeline, statistics, Streamlit app, tests and final report were built by all four members.

## AI Assistance

Generative AI tools (Claude by Anthropic, and ChatGPT by OpenAI) were used for planning, code drafting and explanation. All results were produced by running the code in this repository, and I reviewed the code and results.
