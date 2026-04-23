# src/config.py — Global constants and environment setup
import os
import warnings
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe across threads/subprocesses

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Dataset / target ──────────────────────────────────────────────────────────
TARGET = "risk_level"

# ── Pipeline hyperparameters ──────────────────────────────────────────────────
TEST_SIZE  = 0.20   # fraction of data held out for testing
IQR_K      = 3.0    # multiplier for IQR-based outlier removal (train only)
N_FEATURES = 40     # max features to keep after mutual-information selection

# ── Hyperparameter tuning ─────────────────────────────────────────────────────
ENABLE_TUNING = True   # run RandomizedSearchCV on top-3 CV models
TUNE_N_ITER   = 20     # number of random param combinations per model (cv=3)

# ── Output directory ──────────────────────────────────────────────────────────
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Plot style ─────────────────────────────────────────────────────────────────
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    try:
        plt.style.use("seaborn-whitegrid")
    except OSError:
        pass

sns.set_palette("husl")
