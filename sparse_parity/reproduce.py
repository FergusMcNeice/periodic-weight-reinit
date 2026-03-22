"""
Reproduce all sparse parity results from:
"Periodic Weight Reinitialization Accelerates Grokking Across Task Domains"

Expected runtime: ~1 hour on an RTX 3070 (or similar GPU)
Expected results: See Table 5, 6 in the paper

Usage:
    python reproduce.py              # run all experiments
    python reproduce.py --table 5    # run only Table 5
    python reproduce.py --table 6    # run only Table 6
"""

import os
import sys
import time
import json
import argparse
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))

from train import run_training


SEEDS = [42, 123, 256, 777, 1337]
OUT   = os.path.join(os.path.dirname(__file__), "..", "results", "sparse_parity")


# ==============================================================================
# HELPERS
# ==============================================================================

def save_result(tag, grok_step):
    path = os.path.join(OUT, f"{tag}.json")
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"tag": tag, "grokking_step": grok_step}, f)


def run_condition(label, base_overrides, seeds, run_idx, total_runs):
    results = []
    for seed in seeds:
        run_idx[0] += 1
        tag = f"{label}_s{seed}"
        print(f"\n  [{run_idx[0]}/{total_runs}] {tag}", flush=True)

        overrides         = dict(base_overrides)
        overrides["SEED"] = seed
        overrides["OUTPUT_DIR"] = os.path.join(OUT, tag)

        grok_step = run_training(overrides)
        save_result(tag, grok_step)
        results.append(grok_step)

        step_str = f"step {grok_step}" if grok_step else "no grok"
        print(f"  -> {step_str}", flush=True)
    return results


def summarise(results, label):
    valid = [r for r in results if r is not None]
    if not valid:
        print(f"  {label:<35}: no grok in any seed")
        return {"mean": None, "std": None}
    mean = np.mean(valid)
    std  = np.std(valid)
    print(f"  {label:<35}: {mean:.0f} ± {std:.0f}  (n={len(valid)}/{len(results)})")
    return {"mean": mean, "std": std, "values": valid}


def speedup_str(bl_mean, ri_mean):
    if bl_mean and ri_mean:
        return f"{bl_mean / ri_mean:.2f}x"
    return "—"


def mannwhitney(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    _, p = stats.mannwhitneyu(a, b, alternative="greater")
    return p


# ==============================================================================
# TABLE 5: SPARSE PARITY MAIN (n=40, k=3)
# ==============================================================================

def run_table5():
    print("\n" + "=" * 60, flush=True)
    print("Table 5: Sparse Parity (n=40 k=3, WD=0.05, 5 seeds)", flush=True)
    print("=" * 60, flush=True)

    base = {
        "N": 40, "K": 3, "NUM_TRAIN": 1000, "NUM_VAL": 5000,
        "HIDDEN_DIM": 256, "TOTAL_STEPS": 50000,
        "LEARNING_RATE": 1e-3, "WEIGHT_DECAY": 0.05,
        "REINIT_ENABLED": False,
    }

    conditions = [
        ("t5_base",         {**base}),
        ("t5_reinit200",    {**base, "REINIT_ENABLED": True, "REINIT_INTERVAL": 200, "REINIT_FRACTION": 0.05}),
        ("t5_reinit400",    {**base, "REINIT_ENABLED": True, "REINIT_INTERVAL": 400, "REINIT_FRACTION": 0.05}),
        ("t5_reinit400f2",  {**base, "REINIT_ENABLED": True, "REINIT_INTERVAL": 400, "REINIT_FRACTION": 0.02}),
    ]

    total   = len(conditions) * len(SEEDS)
    idx     = [0]
    results = {}
    for label, cfg in conditions:
        results[label] = run_condition(label, cfg, SEEDS, idx, total)

    print("\nTable 5 Results:", flush=True)
    bl_s = summarise(results["t5_base"], "Baseline")
    for label, cfg in conditions[1:]:
        ri_s = summarise(results[label], label)
        if bl_s["mean"] and ri_s.get("mean"):
            p = mannwhitney([r for r in results["t5_base"] if r],
                            [r for r in results[label] if r])
            print(f"    -> {speedup_str(bl_s['mean'], ri_s['mean'])}  p={p:.4f}", flush=True)

    return results


# ==============================================================================
# TABLE 6: DIFFICULTY SCALING
# ==============================================================================

def run_table6():
    print("\n" + "=" * 60, flush=True)
    print("Table 6: Difficulty Scaling (seed=42)", flush=True)
    print("=" * 60, flush=True)

    configs = [
        ("n20k3",  {"N": 20, "K": 3, "TOTAL_STEPS":  10000}),
        ("n40k3",  {"N": 40, "K": 3, "TOTAL_STEPS":  50000}),
        ("n60k3",  {"N": 60, "K": 3, "TOTAL_STEPS": 100000}),
        ("n80k3",  {"N": 80, "K": 3, "TOTAL_STEPS": 100000}),
        ("n40k5",  {"N": 40, "K": 5, "TOTAL_STEPS": 100000}),
        ("n40k7",  {"N": 40, "K": 7, "TOTAL_STEPS": 100000}),
    ]

    base_common = {
        "NUM_TRAIN": 1000, "NUM_VAL": 5000,
        "HIDDEN_DIM": 256, "LEARNING_RATE": 1e-3, "WEIGHT_DECAY": 0.05,
    }

    total   = len(configs) * 2
    idx     = [0]
    results = {}

    for tag, task_cfg in configs:
        base   = {**base_common, **task_cfg, "REINIT_ENABLED": False}
        reinit = {**base_common, **task_cfg,
                  "REINIT_ENABLED": True, "REINIT_INTERVAL": 200, "REINIT_FRACTION": 0.05}

        bl = run_condition(f"t6_{tag}_base",   base,   [42], idx, total)
        ri = run_condition(f"t6_{tag}_reinit",  reinit, [42], idx, total)
        results[tag] = {"baseline": bl[0], "reinit": ri[0]}

    print("\nTable 6 Results:", flush=True)
    print(f"  {'Config':<12} {'Baseline':>12} {'Reinit':>12} {'Speedup':>10}", flush=True)
    for tag, r in results.items():
        bl_v = str(r["baseline"]) if r["baseline"] else "no grok"
        ri_v = str(r["reinit"])   if r["reinit"]   else "no grok"
        sp   = speedup_str(r["baseline"], r["reinit"])
        print(f"  {tag:<12} {bl_v:>12} {ri_v:>12} {sp:>10}", flush=True)

    return results


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=int, choices=[5, 6],
                        help="Run only this table (default: all)")
    args = parser.parse_args()

    wall_start = time.time()

    if args.table is None or args.table == 5:
        run_table5()
    if args.table is None or args.table == 6:
        run_table6()

    elapsed = time.time() - wall_start
    print(f"\nTotal wall time: {elapsed/3600:.1f}h", flush=True)


if __name__ == "__main__":
    main()
