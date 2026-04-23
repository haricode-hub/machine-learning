# src/utils.py — Shared helper utilities
import os
import matplotlib.pyplot as plt


def save_fig(output_dir: str, filename: str) -> None:
    """Save the current matplotlib figure to *output_dir/filename* and close it."""
    path = os.path.join(output_dir, filename)
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def section(title: str, width: int = 65) -> None:
    """Print a visible section banner to stdout."""
    bar = "=" * width
    print(f"\n{bar}\n{title}\n{bar}")
