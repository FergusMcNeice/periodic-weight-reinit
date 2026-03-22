"""
data.py - Dataset generation for the sparse parity task.

Sparse parity is a classic hard boolean learning problem:
  Input:  binary vector of length n (e.g. n=40)
  Label:  XOR of k specific hidden positions (e.g. k=3)

The network must discover WHICH k positions out of n matter.
All other n-k positions are pure noise.

Why this groks dramatically:
  - Memorization is trivial: learn training inputs -> labels directly
  - But memorization gives EXACTLY 50% val accuracy (binary random chance)
  - Generalization requires discovering the k secret positions (boolean circuit)
  - When the model finds the right positions, val acc jumps 50% -> 100%
    in a single sharp transition.
"""

import torch
import numpy as np


def generate_sparse_parity_dataset(n, k, num_train, num_val, seed):
    """
    Generate a sparse parity dataset.

    Args:
        n          : length of binary input vector (e.g. 40)
        k          : number of relevant positions (e.g. 3)
        num_train  : number of training samples (e.g. 1000)
        num_val    : number of validation samples (e.g. 5000)
        seed       : random seed for reproducibility

    Returns:
        train_inputs    : (num_train, n) float32 tensor of 0s and 1s
        train_labels    : (num_train,)   long tensor of 0s and 1s
        val_inputs      : (num_val, n)   float32 tensor
        val_labels      : (num_val,)     long tensor
        secret_positions: list of k indices — the ground truth
    """
    rng = np.random.default_rng(seed)

    # ---- 1. Choose secret positions ----
    secret_positions = sorted(rng.choice(n, size=k, replace=False).tolist())

    # ---- 2. Sample random binary vectors ----
    # Oversample then deduplicate to guarantee train/val disjointness.
    total_needed = num_train + num_val
    seen         = set()
    inputs_list  = []

    batch_size = min(total_needed * 8, 100000)
    while len(inputs_list) < total_needed:
        batch = rng.integers(0, 2, size=(batch_size, n), dtype=np.uint8)
        for row in batch:
            key = row.tobytes()
            if key not in seen:
                seen.add(key)
                inputs_list.append(row.copy())
                if len(inputs_list) >= total_needed:
                    break

    inputs_np = np.stack(inputs_list[:total_needed], axis=0)  # (total, n)

    # ---- 3. Compute labels (XOR of secret positions) ----
    secret_cols = inputs_np[:, secret_positions]
    labels_np   = np.bitwise_xor.reduce(secret_cols, axis=1)

    # ---- 4. Split into train and val ----
    train_inputs = torch.from_numpy(inputs_np[:num_train].astype(np.float32))
    train_labels = torch.from_numpy(labels_np[:num_train].astype(np.int64))
    val_inputs   = torch.from_numpy(inputs_np[num_train:].astype(np.float32))
    val_labels   = torch.from_numpy(labels_np[num_train:].astype(np.int64))

    return train_inputs, train_labels, val_inputs, val_labels, secret_positions
