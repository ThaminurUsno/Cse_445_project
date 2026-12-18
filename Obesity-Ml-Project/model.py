"""Hasnat (Person 1) - Logistic Regression: model definition and hyper-parameter search space.

The shared preprocessing pipeline (src/preprocessing.py) is added automatically by src/train_models.py,
so every member's model is trained and evaluated under identical conditions.
"""
from sklearn.linear_model import LogisticRegression

RANDOM_STATE = 42

# key -> (estimator, search type, search space). "classifier__" targets the Pipeline step.
SPECS = {
    "logistic_regression": (
        LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        "grid",
        {"classifier__C": [0.01, 0.1, 1, 10, 100], "classifier__class_weight": [None, "balanced"]},
    ),
}
