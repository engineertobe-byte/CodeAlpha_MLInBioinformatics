"""
MLP training utilities for drug discovery activity prediction.
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "drug_discovery_mlp.pkl"


class DrugDiscoveryML:
    """Train, evaluate, and persist a lightweight MLP pipeline."""

    def __init__(self) -> None:
        self.model = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
        )

    def train_and_evaluate(self, features: np.ndarray, target: np.ndarray):
        """Train the model and report local cross-validation accuracy."""
        print("Training MLP neural network locally...")
        scores = cross_val_score(self.model, features, target, cv=3, scoring="accuracy")
        print(
            "Local cross-validation accuracy: "
            f"{scores.mean():.2f} (+/- {scores.std() * 2:.2f})"
        )

        self.model.fit(features, target)
        return self.model

    def save_model(self) -> None:
        """Persist the trained model to local disk."""
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, MODEL_PATH)
        print(f"Model saved locally to {MODEL_PATH}")
