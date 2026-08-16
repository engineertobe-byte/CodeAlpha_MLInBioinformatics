"""
Random Forest training utilities for biotechnology toxicity prediction.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "biotech_rf_model.pkl"


class BiotechMLModel:
    """Train, evaluate, and persist a toxicity classifier."""

    def __init__(self) -> None:
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.feature_cols = [
            "molecular_weight",
            "logP",
            "h_bond_donors",
            "h_bond_acceptors",
            "tpsa",
        ]
        self.target_col = "is_toxic"

    def train(self, dataframe: pd.DataFrame) -> RandomForestClassifier:
        """Train the Random Forest model on the local biotech dataset."""
        features = dataframe[self.feature_cols]
        target = dataframe[self.target_col]

        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.2,
            random_state=42,
            stratify=target,
        )

        print("Training Random Forest model locally...")
        self.model.fit(x_train, y_train)

        predictions = self.model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Non-Toxic", "Toxic"],
            zero_division=0,
        )

        print(f"Model trained. Local test accuracy: {accuracy:.2f}")
        print("\nClassification report:")
        print(report)

        return self.model

    def save_model(self) -> None:
        """Save the trained model locally with joblib."""
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, MODEL_PATH)
        print(f"Model saved locally to {MODEL_PATH}")
