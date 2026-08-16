"""
Local data loading utilities for biotechnology compound records.
"""
from pathlib import Path

import pandas as pd


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "biotech_compounds.csv"


def load_biotech_data() -> pd.DataFrame:
    """Load the embedded biotech dataset from local storage."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Local dataset not found at {DATA_PATH}")

    dataframe = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(dataframe)} compounds from local storage.")
    return dataframe
