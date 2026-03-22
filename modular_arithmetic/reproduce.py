"""
Reproduce all modular arithmetic results from:
"Periodic Weight Reinitialization Accelerates Grokking Across Task Domains"

Expected runtime: ~2-3 hours on an RTX 3070 (or similar GPU)
Expected results: See Table 1, 3, 4 in the paper

Note: Table 2 (layer targeting) and the Grokfast comparison in Table 3
require additional implementation not included in this minimal reproduction
package. Layer targeting can be reproduced by modifying the reinit function
in train.py to only iterate over specific named parameters. The Grokfast
comparison requires the Grokfast package (https://github.com/ironjr/grokfast).

Usage:
    python reproduce.py              # run all experiments
    python reproduce.py --table 1    # run only Table 1
    python reproduce.py --table 3    # run only Table 3
    python reproduce.py --table 4    # run only Table 4
"""

import os
import sys
import time
import json
import argparse
import numpy as np
from scipy import stats

# Add parent directory so config/data/model are importable
sys.path.insert(0, os.path.dirname(__file__))

import config
from train import run_training


SEEDS = [42, 123, 256, 777, 1337]
OUT   = os.path.join(os.path.dirname(__file__), "..", "results", "modular_arithmetic")


# ==============================================================================
# HELPERS
# ==============================================================================

def save_result(tag, grok_step):
    """Persist a single run result as JSON."""
    path = os.path.join(OUT, f"{tag}.json")
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"tag": tag, "grokking_step": grok_step}, f)


def run_condition(label, base_overrides, seeds, run_idx, total_runs):
    """Run one condition across multiple seeds. Returns list of grokking steps."""
    results = []
    for seed in seeds:
        run_idx[0] += 1
        tag = f"{label}_s{seed}"
        print(f"\n  [{run_idx[0]}/{total_runs}] {tag}", flush=True)

        overrides          = dict(base_overrides)
        overrides["SEED"]  = seed
        overrides["OUTPUT_DIR"] = os.path.join(OUT, tag)

        grok_step = run_training(overrides)
        save_result(tag, grok_step)
        results.append(grok_step)

        step_str = f"step {grok_step}" if grok_step else "no grok"
        print(f"  -> {step_str}", flush=True)

    return results


def summarise(results, label):
    """Print mean ± std and speedup vs baseline. Returns dict."""
    valid  = [r for r in results if r is not None]
    if not valid:
        print(f"  {label:<30}: no grok in any seed")
        return {"mean": None, "std": None}
    mean = np.mean(valid)
    std  = np.std(valid)
    print(f"  {label:<30}: {mean:.0f} ± {std:.0f}  (n={len(valid)}/{len(results)})")
    return {"mean": mean, "std": std, "values": valid}


def speedup_str(bl_mean, ri_mean):
    if bl_mean and ri_mean:
        return f"{bl_mean / ri_mean:.2f}x"
    return "—"


def mannwhitney(a, b):
    """Mann-Whitney U p-value (one-sided: a > b)."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    _, p = stats.mannwhitneyu(a, b, alternative="greater")
    return p


# ==============================================================================
# TABLE 1: METHOD COMPARISON (interval=800)
# ==============================================================================

def run_table1():
    print("\n" + "=" * 60, flush=True)
    print("Table 1: Method Comparison (interval=800, WD=0.1, 5 seeds)", flush=True)
    print("=" * 60, flush=True)

    # Table 1 uses interval=800 (the initial exploration interval)
    base = {
        "TOTAL_STEPS":   20000,
        "WEIGHT_DECAY":  0.1,
        "REINIT_ENABLED": False,
    }
    reinit_base = {
        **base,
        "REINIT_ENABLED":  True,
        "REINIT_INTERVAL": 800,
        "REINIT_FRACTION": 0.05,
    }

    total = len(SEEDS) * 2
    idx   = [0]

    bl = run_condition("t1_baseline",    base,        SEEDS, idx, total)
    ri = run_condition("t1_dropreinit",  reinit_base, SEEDS, idx, total)

    print("\nTable 1 Results:", flush=True)
    bl_s = summarise(bl, "Baseline")
    ri_s = summarise(ri, "Dropout Reinit (i=800)")

    if bl_s["mean"] and ri_s["mean"]:
        p = mannwhitney(
            [r for r in bl if r], [r for r in ri if r]
        )
        print(f"\n  Speedup: {speedup_str(bl_s['mean'], ri_s['mean'])}  p={p:.4f}", flush=True)

    return {"baseline": bl_s, "dropout_reinit": ri_s}


# ==============================================================================
# TABLE 3: REINIT-ONLY (interval=400)  — Grokfast omitted
# ==============================================================================

def run_table3():
    print("\n" + "=" * 60, flush=True)
    print("Table 3: Reinit vs Baseline (interval=400, WD=0.1, 5 seeds)", flush=True)
    print("Note: Grokfast comparison requires https://github.com/ironjr/grokfast", flush=True)
    print("=" * 60, flush=True)

    base = {
        "TOTAL_STEPS":    20000,
        "WEIGHT_DECAY":   0.1,
        "REINIT_ENABLED": False,
    }
    reinit = {
        **base,
        "REINIT_ENABLED":  True,
        "REINIT_INTERVAL": 400,
        "REINIT_FRACTION": 0.05,
    }

    total = len(SEEDS) * 2
    idx   = [0]

    bl = run_condition("t3_baseline", base,   SEEDS, idx, total)
    ri = run_condition("t3_reinit",   reinit, SEEDS, idx, total)

    print("\nTable 3 Results:", flush=True)
    bl_s = summarise(bl, "Baseline")
    ri_s = summarise(ri, "Reinit (i=400)")

    if bl_s["mean"] and ri_s["mean"]:
        p = mannwhitney([r for r in bl if r], [r for r in ri if r])
        print(f"\n  Speedup: {speedup_str(bl_s['mean'], ri_s['mean'])}  p={p:.4f}", flush=True)

    return {"baseline": bl_s, "reinit_i400": ri_s}


# ==============================================================================
# TABLE 4: WEIGHT DECAY SWEEP
# ==============================================================================

def run_table4():
    print("\n" + "=" * 60, flush=True)
    print("Table 4: Weight Decay Sweep (reinit i=400, seed=42)", flush=True)
    print("=" * 60, flush=True)

    wd_configs = [
        (0.05, 100000),
        (0.10,  50000),
        (0.20,  15000),
        (0.50,  10000),
        (0.80,  10000),
    ]

    results = {}
    total   = len(wd_configs) * 2
    idx     = [0]

    for wd, steps in wd_configs:
        wd_tag = f"wd{wd}".replace(".", "p")
        base   = {"SEED": 42, "WEIGHT_DECAY": wd, "TOTAL_STEPS": steps, "REINIT_ENABLED": False}
        reinit = {**base, "REINIT_ENABLED": True, "REINIT_INTERVAL": 400, "REINIT_FRACTION": 0.05}

        bl = run_condition(f"t4_base_{wd_tag}",   base,   [42], idx, total)
        ri = run_condition(f"t4_reinit_{wd_tag}",  reinit, [42], idx, total)
        results[wd] = {"baseline": bl[0], "reinit": ri[0]}

    print("\nTable 4 Results:", flush=True)
    print(f"  {'WD':<8} {'Baseline':>10} {'Reinit':>10} {'Speedup':>10}", flush=True)
    for wd, r in results.items():
        bl_v = r["baseline"] or "no grok"
        ri_v = r["reinit"]   or "no grok"
        sp   = speedup_str(r["baseline"], r["reinit"])
        print(f"  {wd:<8} {str(bl_v):>10} {str(ri_v):>10} {sp:>10}", flush=True)

    return results


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=int, choices=[1, 3, 4],
                        help="Run only this table (default: all)")
    args = parser.parse_args()

    wall_start = time.time()

    if args.table is None or args.table == 1:
        run_table1()
    if args.table is None or args.table == 3:
        run_table3()
    if args.table is None or args.table == 4:
        run_table4()

    elapsed = time.time() - wall_start
    print(f"\nTotal wall time: {elapsed/3600:.1f}h", flush=True)


if __name__ == "__main__":
    main()
