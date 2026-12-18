"""Train ONLY Hasnat's model(s) with the shared pipeline.

Run from the project root:
    python -m team.hasnat_logistic_regression.train
"""
from src.train_models import train_member

if __name__ == "__main__":
    train_member("hasnat")
