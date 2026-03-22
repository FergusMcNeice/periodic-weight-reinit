# Periodic Weight Reinitialization Accelerates Grokking

Code for the paper: **"Periodic Weight Reinitialization Accelerates Grokking Across Task Domains"**

## Key Result

Periodically reinitializing 5% of random model weights every 400 training steps
accelerates grokking by **4.73× on modular arithmetic** and **7.67× on sparse parity**.

The complete technique:

```python
if step % 400 == 0:
    for p in model.parameters():
        mask   = torch.rand_like(p.data) < 0.05
        fan_in = p.shape[-1] if p.dim() > 1 else p.shape[0]
        std    = (2.0 / fan_in) ** 0.5
        p.data[mask] = torch.randn(mask.sum(), device=p.device) * std
```

Six lines. No special data. No gradient modification. No computational overhead.

![Figure 1](figures/figure1_hero.png)
*Validation accuracy on modular division mod 97. Baseline (dark) groks at step ~11,500.
With periodic reinitialization (blue), grokking occurs at step ~2,800 — a 4.73× speedup.*

## Summary of Results

| Experiment | Baseline | Reinit | Speedup | p-value |
|---|---|---|---|---|
| Modular division (Table 1, i=800) | 11,920 | 3,640 | 3.27× | < 0.0001 |
| Modular division (Table 3, i=400) | 11,920 | 2,520 | 4.73× | < 0.0001 |
| Sparse parity n=40 (Table 5)      | 29,600 | 3,860 | 7.67× | < 0.0001 |
| Sparse parity n=60 (Table 6)      | >100,000 | 52,500 | ∞ | — |

## Setup

```bash
git clone https://github.com/[username]/periodic-weight-reinit.git
cd periodic-weight-reinit
pip install -r requirements.txt
```

Requires Python 3.9+ and a CUDA-capable GPU (tested on RTX 3070, 8GB VRAM).

## Reproduce Paper Results

### Modular Arithmetic (Tables 1, 3, 4)

```bash
cd modular_arithmetic
python reproduce.py              # all tables (~2-3 hours)
python reproduce.py --table 1    # Table 1 only (~1 hour)
python reproduce.py --table 3    # Table 3 only (~1 hour)
python reproduce.py --table 4    # Table 4 only (~30 min)
```

### Sparse Parity (Tables 5, 6)

```bash
cd sparse_parity
python reproduce.py              # all tables (~1 hour)
python reproduce.py --table 5    # Table 5 only (~30 min)
python reproduce.py --table 6    # Table 6 only (~30 min)
```

### Run a Single Experiment

```bash
# Modular arithmetic with reinit (paper defaults: interval=400, fraction=5%)
cd modular_arithmetic
python train.py

# Baseline (no reinit)
python train.py --no-reinit

# Different seed
python train.py --seed 123
```

```bash
# Sparse parity with reinit
cd sparse_parity
python train.py

# Baseline
python train.py --no-reinit
```

## Repository Structure

```
├── modular_arithmetic/
│   ├── config.py        # all hyperparameters (paper's exact settings)
│   ├── data.py          # modular division dataset (mod 97)
│   ├── model.py         # 2-layer decoder-only transformer (~422K params)
│   ├── train.py         # training loop with optional reinit
│   └── reproduce.py     # reproduce all modular arithmetic results
├── sparse_parity/
│   ├── data.py          # sparse parity dataset (n=40, k=3)
│   ├── model.py         # 2-layer ReLU MLP (~76K params)
│   ├── train.py         # training loop with optional reinit
│   └── reproduce.py     # reproduce all sparse parity results
├── figures/             # publication figures (PNG)
├── results/             # raw experiment logs (JSON)
│   ├── modular_arithmetic/
│   └── sparse_parity/
└── paper/               # place paper PDF here
```

## How It Works

Standard grokking: the model memorizes training data quickly, then takes
thousands of additional steps to generalize. The memorization circuit learns
fast but is parameter-inefficient. The generalization circuit learns slowly
but is structurally compact.

Periodic reinitialization disrupts both circuits simultaneously, but the
compact generalization circuit recovers faster. Over repeated cycles of
destroy-and-recover, the generalization circuit accumulates advantage:

![Figure 6](figures/figure6_dynamics.png)
*Each perturbation spikes training loss (bottom) and drops validation accuracy
(top). But each recovery reaches a higher level than the last. The generalizing
circuit gets stronger with each cycle.*

Key findings:
- **The mechanism is pure perturbation** — random noise works as well as structured data
- **Memorization lives in attention + FFN**, not embeddings (Section 3.4)
- **Effect is strongest at low weight decay** — 8.88× at WD=0.05 (Table 4)
- **Enables previously impossible grokking** — sparse parity n=60 (Table 6)
- **Subsumes Grokfast** — combining both yields no additional benefit (Table 3)

## Notes

- **Table 2 (Layer Targeting)** requires modifying the reinit function to
  iterate over specific named parameters (e.g. only `attn` or `ffn` weights).
  Not included in the minimal reproduction scripts — see the paper for details.

- **Table 3 (Grokfast comparison)** requires the
  [Grokfast package](https://github.com/ironjr/grokfast).
  The reinit-only rows are fully reproduced by `reproduce.py --table 3`.

- Results may vary slightly across hardware and PyTorch versions due to
  floating-point non-determinism. All reported results used PyTorch 2.6.0+cu124
  on an NVIDIA RTX 3070. Statistical significance is established across
  5 random seeds per condition.

## Citation

```bibtex
@article{mcneice2026periodic,
  title={Periodic Weight Reinitialization Accelerates Grokking Across Task Domains},
  author={McNeice, Fergus},
  year={2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
