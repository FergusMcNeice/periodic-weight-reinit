"""
data.py - Modular arithmetic dataset generation.

Creates all (a, b) -> (a OP b) mod p pairs, shuffles them, and splits
into train/val sets. The entire dataset fits in GPU memory as a single
tensor, so no DataLoader overhead is needed.

Input format to the model: [a, b, EQUALS_TOKEN] -> predict output token
Vocabulary: tokens 0..p-1 represent numbers, token p is the "=" delimiter.
"""

import torch
import config


def mod_inverse(a, p):
    """
    Compute modular inverse of a mod p using Fermat's little theorem.
    Only valid when p is prime: a^{-1} = a^{p-2} mod p.
    """
    return pow(a, p - 2, p)


def generate_dataset():
    """
    Generate the full modular arithmetic dataset.

    Returns:
        train_inputs:  (N_train, 3) tensor of [a, b, EQUALS_TOKEN]
        train_labels:  (N_train,) tensor of target values
        val_inputs:    (N_val, 3) tensor of [a, b, EQUALS_TOKEN]
        val_labels:    (N_val,) tensor of target values

    The EQUALS_TOKEN is config.PRIME (so vocab size = PRIME + 1).
    """
    p = config.PRIME
    equals_token = p  # token id for "=" delimiter

    # ---- pick the operation ----
    op_name = config.OPERATION.lower()
    if op_name == "add":
        op_fn = lambda a, b: (a + b) % p
    elif op_name == "subtract":
        op_fn = lambda a, b: (a - b) % p
    elif op_name == "multiply":
        op_fn = lambda a, b: (a * b) % p
    elif op_name == "divide":
        # a / b mod p = a * b^{-1} mod p. Skip b=0 (no inverse).
        op_fn = lambda a, b: (a * mod_inverse(b, p)) % p
    else:
        raise ValueError(f"Unknown operation: {op_name}. Use add/subtract/multiply/divide.")

    # ---- generate all pairs ----
    all_inputs = []
    all_labels = []
    for a in range(p):
        for b in range(p):
            if op_name == "divide" and b == 0:
                continue  # skip division by zero
            all_inputs.append([a, b, equals_token])
            all_labels.append(op_fn(a, b))

    all_inputs = torch.tensor(all_inputs, dtype=torch.long)
    all_labels = torch.tensor(all_labels, dtype=torch.long)

    # ---- shuffle with fixed seed for reproducibility ----
    torch.manual_seed(config.SEED)
    n = len(all_labels)
    perm = torch.randperm(n)
    all_inputs = all_inputs[perm]
    all_labels = all_labels[perm]

    # ---- split into train and validation ----
    n_train      = int(n * config.TRAIN_FRACTION)
    train_inputs = all_inputs[:n_train]
    train_labels = all_labels[:n_train]
    val_inputs   = all_inputs[n_train:]
    val_labels   = all_labels[n_train:]

    print(f"Dataset: {op_name} mod {p}")
    print(f"  Total pairs: {n}")
    print(f"  Train: {len(train_labels)} ({config.TRAIN_FRACTION*100:.0f}%)")
    print(f"  Val:   {len(val_labels)} ({(1-config.TRAIN_FRACTION)*100:.0f}%)")

    return train_inputs, train_labels, val_inputs, val_labels
