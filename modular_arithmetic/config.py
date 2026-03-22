"""
Configuration for modular arithmetic grokking experiments.
These are the exact settings used in the paper.
"""

# Task
PRIME          = 97
OPERATION      = "divide"
TRAIN_FRACTION = 0.5

# Model
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2
D_FF    = 512
DROPOUT = 0.0

# Training
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 0.1
ADAM_BETA1    = 0.9
ADAM_BETA2    = 0.98
TOTAL_STEPS   = 20000
FULL_BATCH    = True

# Periodic Weight Reinitialization
REINIT_ENABLED  = True
REINIT_INTERVAL = 400
REINIT_FRACTION = 0.05

# Logging
LOG_EVERY       = 200
SEED            = 42
DEVICE          = "auto"
OUTPUT_DIR      = "outputs"
GROK_THRESHOLD  = 0.90
