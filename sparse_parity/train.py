"""
train.py - Clean reference training script for sparse parity grokking.

Full-batch training: all 1000 training samples fit trivially in GPU memory.
The model is trained until it groks (val_acc > 0.90) or TOTAL_STEPS is reached.

Usage:
    python train.py                   # train with settings below
    python train.py --no-reinit       # baseline (no reinitialization)
    python train.py --seed 123        # different random seed

Results are saved to OUTPUT_DIR/training_log.json.
"""

import os
import sys
import json
import time
import math
import argparse
import torch
import torch.nn as nn

# ── Config (paper's canonical settings) ───────────────────────────────────────

# Task
N         = 40      # input vector length
K         = 3       # number of secret positions
NUM_TRAIN = 1000    # training samples
NUM_VAL   = 5000    # validation samples
HIDDEN_DIM = 256    # MLP hidden layer width

# Training
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 0.05
TOTAL_STEPS   = 50000

# Periodic Weight Reinitialization
REINIT_ENABLED  = True
REINIT_INTERVAL = 200     # steps between reinit events
REINIT_FRACTION = 0.05    # fraction of weights replaced each event

# Logging
LOG_EVERY      = 100
SEED           = 42
DEVICE         = "auto"
OUTPUT_DIR     = "outputs"
GROK_THRESHOLD = 0.90

# ──────────────────────────────────────────────────────────────────────────────


# ==============================================================================
# PERIODIC WEIGHT REINITIALIZATION
# ==============================================================================

def reinit_weights(model, fraction, rng):
    """
    Reinitialize a random fraction of each weight tensor with Kaiming-scale noise.

    Identical logic to the modular arithmetic version. The mechanism is
    task-agnostic: randomly destroy a fraction of weights, forcing the network
    to re-learn from the remaining weights. The compact generalization circuit
    (sparse XOR logic over k positions) recovers faster than the memorization
    circuit, so repeated cycles accelerate grokking.

    Args:
        model    : the ParityMLP
        fraction : probability each weight element is replaced (e.g. 0.05 = 5%)
        rng      : torch.Generator (separate from training RNG)
    """
    total_reinit = 0
    for p in model.parameters():
        if p.dim() == 0:
            continue
        mask = torch.rand(p.data.shape, generator=rng, device=p.device) < fraction
        if mask.any():
            fan_in = p.shape[-1] if p.dim() > 1 else p.shape[0]
            std    = (2.0 / fan_in) ** 0.5
            p.data[mask] = torch.randn(mask.sum(), generator=rng, device=p.device) * std
            total_reinit += mask.sum().item()
    return total_reinit


# ==============================================================================
# METRICS
# ==============================================================================

def compute_accuracy(logits, labels):
    return (logits.argmax(dim=-1) == labels).float().mean().item()


# ==============================================================================
# TRAINING
# ==============================================================================

def run_training(overrides=None):
    """
    Run one sparse parity training experiment.

    Args:
        overrides: optional dict of config overrides (used by reproduce.py).

    Returns:
        grokking_step (int) or None if model never grokked.
    """
    # Apply overrides by patching module-level globals
    g = globals()
    if overrides:
        for k, v in overrides.items():
            if k in g:
                g[k] = v

    # Snapshot config values (in case globals were mutated by overrides)
    n          = g["N"]
    k          = g["K"]
    num_train  = g["NUM_TRAIN"]
    num_val    = g["NUM_VAL"]
    hidden_dim = g["HIDDEN_DIM"]
    lr         = g["LEARNING_RATE"]
    wd         = g["WEIGHT_DECAY"]
    total_steps   = g["TOTAL_STEPS"]
    reinit_enabled  = g["REINIT_ENABLED"]
    reinit_interval = g["REINIT_INTERVAL"]
    reinit_fraction = g["REINIT_FRACTION"]
    log_every  = g["LOG_EVERY"]
    seed       = g["SEED"]
    output_dir = g["OUTPUT_DIR"]
    grok_threshold = g["GROK_THRESHOLD"]
    device_cfg = g["DEVICE"]

    # ---- Device ----
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device_cfg == "auto" else device_cfg
    print(f"Device: {device}", flush=True)

    # ---- Reproducibility ----
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)

    # ---- Data ----
    from data import generate_sparse_parity_dataset
    train_inputs, train_labels, val_inputs, val_labels, secret_pos = \
        generate_sparse_parity_dataset(n, k, num_train, num_val, seed)

    train_inputs = train_inputs.to(device)
    train_labels = train_labels.to(device)
    val_inputs   = val_inputs.to(device)
    val_labels   = val_labels.to(device)

    print(f"Task: n={n} k={k} | secret positions: {secret_pos}", flush=True)

    # ---- Model ----
    from model import ParityMLP
    net = ParityMLP(input_dim=n, hidden_dim=hidden_dim, num_classes=2).to(device)
    print(f"Model parameters: {net.count_parameters():,}", flush=True)

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=lr,
        weight_decay=wd,
        betas=(0.9, 0.98),
    )
    criterion = nn.CrossEntropyLoss()

    # Separate reinit RNG
    reinit_rng = torch.Generator(device=device)
    reinit_rng.manual_seed(seed + 999999)

    # ---- Logging ----
    os.makedirs(output_dir, exist_ok=True)
    log = {
        "config": {
            "n": n, "k": k, "num_train": num_train, "hidden_dim": hidden_dim,
            "lr": lr, "weight_decay": wd, "total_steps": total_steps,
            "reinit_enabled": reinit_enabled, "reinit_interval": reinit_interval,
            "reinit_fraction": reinit_fraction, "seed": seed,
        },
        "secret_positions": secret_pos,
        "steps":        [],
        "train_acc":    [],
        "val_acc":      [],
        "train_loss":   [],
        "val_loss":     [],
        "reinit_steps": [],
        "grokking_step": None,
    }

    reinit_label = (f"reinit every {reinit_interval} steps, fraction={reinit_fraction}"
                    if reinit_enabled else "no reinit")
    print(f"\nTraining: {total_steps} steps | WD={wd} | {reinit_label}", flush=True)

    # ---- Training loop ----
    start_time    = time.time()
    grokking_step = None

    for step in range(1, total_steps + 1):

        # -- Forward + backward (full batch) --
        net.train()
        logits = net(train_inputs)
        loss   = criterion(logits, train_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # -- Periodic Weight Reinitialization --
        if reinit_enabled and step % reinit_interval == 0 and step > 0:
            reinit_weights(net, reinit_fraction, reinit_rng)
            log["reinit_steps"].append(step)

        # -- Logging --
        if step % log_every == 0 or step == 1:
            net.eval()
            with torch.no_grad():
                t_logits = net(train_inputs)
                t_loss   = criterion(t_logits, train_labels).item()
                t_acc    = compute_accuracy(t_logits, train_labels)
                v_logits = net(val_inputs)
                v_loss   = criterion(v_logits, val_labels).item()
                v_acc    = compute_accuracy(v_logits, val_labels)

            log["steps"].append(step)
            log["train_acc"].append(t_acc)
            log["val_acc"].append(v_acc)
            log["train_loss"].append(t_loss)
            log["val_loss"].append(v_loss)

            print(f"  step {step:>6}/{total_steps}  train={t_acc:.3f}  val={v_acc:.3f}",
                  flush=True)

            if grokking_step is None and v_acc >= grok_threshold:
                grokking_step       = step
                log["grokking_step"] = step
                print(f"  *** GROKKED at step {step} ***", flush=True)

    # ---- Save ----
    log["total_time_seconds"] = time.time() - start_time
    log_path = os.path.join(output_dir, "training_log.json")
    with open(log_path, "w") as f:
        json.dump(log, f)

    status = f"grokked at step {grokking_step}" if grokking_step else "did NOT grok"
    print(f"\nDone — {status}  ({log['total_time_seconds']:.1f}s)", flush=True)
    print(f"Results saved to {log_path}", flush=True)

    return grokking_step


# ==============================================================================
# CLI
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sparse parity grokking model")
    parser.add_argument("--no-reinit", action="store_true",
                        help="Disable periodic weight reinitialization (baseline mode)")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    overrides = {}
    if args.no_reinit:
        overrides["REINIT_ENABLED"] = False
    if args.seed is not None:
        overrides["SEED"] = args.seed

    run_training(overrides if overrides else None)
