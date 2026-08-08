"""
Unsupervised Machine Learning Engine for Bioinformatics.
Groups molecules by structural similarity to identify potential new indications
for existing drugs (Drug Repurposing - a key ML application in bioinformatics).
"""
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler


class BioClusteringEngine:
    def __init__(self, eps: float = 0.5, min_samples: int = 2):
        """
        Using DBSCAN as it doesn't require specifying the number of clusters (K)
        and can find arbitrarily shaped structural similarities.
        """
        self.model = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
        self.scaler = StandardScaler()

    def fit_and_predict(self, fingerprints: np.ndarray) -> np.ndarray:
        """
        Scales the binary fingerprints and performs unsupervised clustering.
        Returns cluster labels (-1 means noise/outlier).
        """
        scaled_data = self.scaler.fit_transform(fingerprints)
        labels = self.model.fit_predict(scaled_data)
        return labels
