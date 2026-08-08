"""
Local Chemoinformatics Utilities.
Generates molecular fingerprints without relying on external C++ libraries (like RDKit)
or cloud APIs, keeping the pipeline 100% local and lightweight.
Uses a deterministic hash-based fingerprinting method (simulating MACCS/ECFP).
"""
import hashlib
import numpy as np


def smiles_to_fingerprint(smiles: str, n_bits: int = 256) -> np.ndarray:
    """
    Converts a SMILES string into a binary fingerprint vector.
    This is a pedagogical hash-based simulation of molecular substructure hashing.
    """
    fingerprint = np.zeros(n_bits, dtype=int)
    
    # Extract simple k-mers (substructures) from the SMILES string
    k = 3
    for i in range(len(smiles) - k + 1):
        kmer = smiles[i:i+k]
        
        # Hash the k-mer to determine which bit to flip
        hash_obj = hashlib.sha256(kmer.encode('utf-8'))
        bit_index = int(hash_obj.hexdigest(), 16) % n_bits
        
        fingerprint[bit_index] = 1
        
    return fingerprint
