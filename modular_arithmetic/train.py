"""
train.py - Clean reference training script for modular arithmetic grokking.

This is the canonical implementation used in the paper. Read it top-to-bottom
to understand the full experimental setup.

Usage:
    python train.py                   # train with settings from config.py
    python train.py --no-reinit       # baseline (no reinitialization)
    python train.py --seed 123        # different random seed

Results are saved to config.OUTPUT_DIR/training_log.json.
"""

import os
import sys
import json
import time
import math
import argparse
import torch
import torch.nn as nn

import config
import data
import model as model_module


# ==============================================================================
# PERIODIC WEIGHT REINITIALIZATION
# ==============================================================================

def reinit_weights(model, fraction, rng):
    """
    Reinitialize a random fraction of each weight tensor with Kaiming-scale noise.

    This is the core intervention from the paper. Every REINIT_INTERVAL steps,
    each weight element is independently replaced with probability `fraction`.
    Fresh values are drawn from N(0, std) where std = sqrt(2/fan_in) — the
    same Kaiming initialization used at model creation.

    Why this works (hypothesis): both the memorization circuit and the
    generalization circuit are disrupted equally. But the generalization circuit
    (compact, structurally robust) recovers faster in each cycle. Over repeated
    cycles, it accumulates advantage until it dominates — triggering grokking.

    Args:
        model    : the GrokkingTransformer
        fraction : probability each weight element is replaced (e.g. 0.05 = 5%)
        rng      : torch.Generator (separate from training RNG for reproducibility)
    """
    total_reinit = 0
    for p in model.parameters():
        if p.dim() == 0:
            continue  # skip scalar parameters

        # Roll the dice: which weights get replaced this cycle?
        mask = torch.rand(p.data.shape, generator=rng, device=p.device) < fraction

        if mask.any():
            # Kaiming-scale noise: std = sqrt(2 / fan_in)
            fan_in = p.shape[-1] if p.dim() > 1 else p.shape[0]
            std    = (2.0 / fan_in) ** 0.5

            # Draw fresh values and write them into the selected positions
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

def run_training(cfg=None):
    """
    Run one modular arithmetic training experiment.

    Args:
        cfg: optional dict of config overrides (used by reproduce.py).
             Any key matching a config.py attribute overrides it for this run.

    Returns:
        grokking_step (int) or None if model never grokked.
    """
    # Apply any per-run overrides (used when reproduce.py sweeps seeds/configs)
    if cfg:
        for k, v in cfg.items():
            if hasattr(config, k):
                setattr(config, k, v)

    # ---- Device ----
    if config.DEVICE == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.DEVICE
    print(f"Device: {device}", flush=True)

    # ---- Reproducibility ----
    torch.manual_seed(config.SEED)
    if device == "cuda":
        torch.cuda.manual_seed(config.SEED)

    # ---- Data ----
    # Full-batch training: the entire dataset is a single tensor on the GPU.
    # For 97 mod p divide, this is ~9,312 train + ~9,312 val pairs — tiny.
    train_inputs, train_labels, val_inputs, val_labels = data.generate_dataset()
    train_inputs = train_inputs.to(device)
    train_labels = train_labels.to(device)
    val_inputs   = val_inputs.to(device)
    val_labels   = val_labels.to(device)

    # ---- Model ----
    net = model_module.GrokkingTransformer().to(device)
    print(f"Model parameters: {net.count_parameters():,}", flush=True)

    # ---- Optimizer ----
    # AdamW with specific betas following Power et al. (2022).
    # Weight decay is the key hyperparameter — higher WD -> faster grokking
    # even without reinit. Our method provides the same benefit at lower WD.
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=config.LEARNING_RATE,
        betas=(config.ADAM_BETA1, config.ADAM_BETA2),
        weight_decay=config.WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss()

    # Separate RNG for reinit so it doesn't disturb the gradient RNG stream.
    # This ensures identical gradient trajectories with/without reinit up to
    # the point where reinit actually changes weights.
    reinit_rng = torch.Generator(device=device)
    reinit_rng.manual_seed(config.SEED + 999999)

    # ---- Logging ----
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    log = {
        "config":        {k: getattr(config, k) for k in dir(config) if k.isupper()},
        "steps":         [],
        "train_loss":    [],
        "val_loss":      [],
        "train_acc":     [],
        "val_acc":       [],
        "reinit_steps":  [],
        "grokking_step": None,
    }

    reinit_label = (f"reinit every {config.REINIT_INTERVAL} steps, "
                    f"fraction={config.REINIT_FRACTION}"
                    if config.REINIT_ENABLED else "no reinit")
    print(f"\nTraining: {config.TOTAL_STEPS} steps | WD={config.WEIGHT_DECAY} | {reinit_label}",
          flush=True)

    # ---- Training loop ----
    start_time    = time.time()
    grokking_step = None

    for step in range(1, config.TOTAL_STEPS + 1):

        # -- Forward + backward (full batch) --
        net.train()
        logits = net(train_inputs)
        loss   = criterion(logits, train_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # -- Periodic Weight Reinitialization --
        # Fires every REINIT_INTERVAL steps. This is the paper's core contribution.
        if config.REINIT_ENABLED and step % config.REINIT_INTERVAL == 0 and step > 0:
            n_reinit = reinit_weights(net, config.REINIT_FRACTION, reinit_rng)
            log["reinit_steps"].append(step)

        # -- Logging --
        if step % config.LOG_EVERY == 0 or step == 1:
            net.eval()
            with torch.no_grad():
                t_logits = net(train_inputs)
                t_loss   = criterion(t_logits, train_labels).item()
                t_acc    = compute_accuracy(t_logits, train_labels)

                v_logits = net(val_inputs)
                v_loss   = criterion(v_logits, val_labels).item()
                v_acc    = compute_accuracy(v_logits, val_labels)

            log["steps"].append(step)
            log["train_loss"].append(t_loss)
            log["val_loss"].append(v_loss)
            log["train_acc"].append(t_acc)
            log["val_acc"].append(v_acc)

            print(f"  step {step:>6}/{config.TOTAL_STEPS}  "
                  f"train={t_acc:.3f}  val={v_acc:.3f}", flush=True)

            # Grokking detection: first step val_acc crosses the threshold
            if grokking_step is None and v_acc >= config.GROK_THRESHOLD:
                grokking_step              = step
                log["grokking_step"]       = step
                print(f"  *** GROKKED at step {step} ***", flush=True)

    # ---- Save results ----
    log["total_time_seconds"] = time.time() - start_time
    log_path = os.path.join(config.OUTPUT_DIR, "training_log.json")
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
    parser = argparse.ArgumentParser(description="Train modular arithmetic grokking model")
    parser.add_argument("--no-reinit", action="store_true",
                        help="Disable periodic weight reinitialization (baseline mode)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    args = parser.parse_args()

    if args.no_reinit:
        config.REINIT_ENABLED = False
    if args.seed is not None:
        config.SEED = args.seed

    run_training()
