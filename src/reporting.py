"""Output of aggregate tables and static figures into results/."""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
_START = time.time()


def log(message: str) -> None:
    """Progress message with the elapsed time."""
    print(f"[{time.time() - _START:8.1f}s] {message}", flush=True)


def save_table(frame: pd.DataFrame, name: str) -> Path:
    """Aggregate table as results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    frame.to_csv(path, index=False, float_format="%.6g")
    log(f"saved {path.name}\n{frame.to_string(index=False, max_rows=120)}")
    return path


def save_figure(figure: plt.Figure, name: str) -> Path:
    """Static figure as results/<name>.png."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path
