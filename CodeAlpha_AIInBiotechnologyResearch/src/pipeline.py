"""
Main execution pipeline for the biotechnology mini-project.
"""
import pandas as pd

from .data_loader import load_biotech_data
from .ml_model import BiotechMLModel


def run_pipeline() -> None:
    """Run local training, evaluation, persistence, and example inference."""
    print("Starting AI/ML in Biotechnology Research pipeline...")

    dataframe = load_biotech_data()

    ml_engine = BiotechMLModel()
    ml_engine.train(dataframe)
    ml_engine.save_model()

    print("\nRunning local inference on a new compound...")
    new_compound = pd.DataFrame(
        {
            "molecular_weight": [300.40],
            "logP": [2.10],
            "h_bond_donors": [2],
            "h_bond_acceptors": [4],
            "tpsa": [70.50],
        }
    )

    prediction = ml_engine.model.predict(new_compound)[0]
    result = "Toxic" if prediction == 1 else "Non-Toxic"
    print(f"Predicted toxicity: {result}")
    print("\nPipeline complete. All operations executed 100% locally.")


if __name__ == "__main__":
    run_pipeline()
