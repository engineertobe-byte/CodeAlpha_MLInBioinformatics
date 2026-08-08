"""
Main Local BioML Pipeline.
Fulfills Bioinformatics Task 4: Applications of ML in Bioinformatics.
Loads local drug data, generates fingerprints, clusters them,
and outputs potential drug repurposing candidates.
Zero cloud, zero API calls.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from .chem_utils import smiles_to_fingerprint
from .clustering_engine import BioClusteringEngine


def run_biomedical_pipeline():
    print("🧬 Starting Local ML in Bioinformatics Pipeline (Drug Repurposing)...")
    
    # 1. Load Local Data (No PubChem API)
    data_path = Path("data/local_drugs.csv")
    if not data_path.exists():
        raise FileNotFoundError("Local dataset missing. Ensure data/local_drugs.csv exists.")
        
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} molecules from local storage.")
    
    # 2. Generate Molecular Fingerprints Locally
    print("Generating local structural fingerprints...")
    fingerprints = np.array([smiles_to_fingerprint(smiles) for smiles in df['smiles']])
    
    # 3. Run Unsupervised ML Clustering
    print("Running DBSCAN unsupervised clustering...")
    engine = BioClusteringEngine(eps=0.8, min_samples=2)
    df['cluster_label'] = engine.fit_and_predict(fingerprints)
    
    # 4. Analyze Results for Drug Repurposing
    print("\n--- Clustering Results (Structural Similarity Groups) ---")
    for label in sorted(df['cluster_label'].unique()):
        if label == -1:
            group_name = "Outliers (Unique Structures)"
        else:
            group_name = f"Cluster {label} (Potential Repurposing Candidates)"
            
        subset = df[df['cluster_label'] == label]
        print(f"\n[{group_name}]")
        for _, row in subset.iterrows():
            print(f"  - {row['drug_id']} ({row['indication']}): {row['smiles'][:30]}...")
            
    # 5. Save Results Locally
    output_path = Path("results/clustering_output.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Pipeline complete. Results saved locally to {output_path}")


if __name__ == "__main__":
    run_biomedical_pipeline()
