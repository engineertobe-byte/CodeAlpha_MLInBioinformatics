"""
Main execution pipeline for the AI in Drug Discovery mini-project.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .drug_discovery_ml import DrugDiscoveryML
from .fingerprinter import smiles_to_fingerprint


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "drug_targets.csv"


def run_drug_discovery() -> None:
    """Run local fingerprinting, training, persistence, and sample inference."""
    print("Starting AI in Drug Discovery pipeline...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Local dataset missing at {DATA_PATH}")

    dataframe = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(dataframe)} drug candidates from local storage.")

    print("Generating local molecular fingerprints...")
    features = np.array([smiles_to_fingerprint(smiles) for smiles in dataframe["smiles"]])
    target = dataframe["is_active"].to_numpy()

    ml_engine = DrugDiscoveryML()
    ml_engine.train_and_evaluate(features, target)
    ml_engine.save_model()

    print("\nRunning local inference on a new molecule...")
    new_smiles = "CC(=O)Oc1ccccc1C(=O)O"
    new_fingerprint = smiles_to_fingerprint(new_smiles).reshape(1, -1)

    prediction = ml_engine.model.predict(new_fingerprint)[0]
    result = "Active" if prediction == 1 else "Inactive"
    print(f"Molecule: {new_smiles} | Predicted activity: {result}")
    print("\nPipeline complete. All operations executed 100% locally.")


if __name__ == "__main__":
    run_drug_discovery()
