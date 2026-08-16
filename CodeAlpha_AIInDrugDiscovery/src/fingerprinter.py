"""
Local molecular fingerprint generation from SMILES strings.
"""
import hashlib

import numpy as np


def smiles_to_fingerprint(smiles: str, n_bits: int = 128) -> np.ndarray:
    """Convert a SMILES string into a binary fingerprint using k-mer hashing."""
    fingerprint = np.zeros(n_bits, dtype=int)
    k_mer_size = 3

    for index in range(len(smiles) - k_mer_size + 1):
        k_mer = smiles[index : index + k_mer_size]
        digest = hashlib.sha256(k_mer.encode("utf-8")).hexdigest()
        bit_index = int(digest, 16) % n_bits
        fingerprint[bit_index] = 1

    return fingerprint
