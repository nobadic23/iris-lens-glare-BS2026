"""Histogrami Hammingove udaljenosti genuine/impostor -> results/figures/hd_hist.png"""
import sys
# --- putanje ---
from pathlib import Path as _P
_src = _P(__file__).resolve()
while _src.name != "src":
    _src = _src.parent
_dirs = [_src, _src / "odsjaj"] + [d for d in (_src / "lece").iterdir()
                                   if d.is_dir() and d.name != "__pycache__"]
for _d in _dirs:
    if _d.exists():
        sys.path.insert(0, str(_d))
# --- kraj putanja ---

from pathlib import Path


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluate import compute_metrics, CACHE_DIR

VARIANTS = [("A", "bez leće"), ("A_cos1", "cos1"), ("A_cos2", "cos2")]

if __name__ == "__main__":
    thr = compute_metrics(pd.read_csv(CACHE_DIR / "scores_A.csv"))["EER prag (HD)"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, (v, title) in zip(axes, VARIANTS):
        sc = pd.read_csv(CACHE_DIR / f"scores_{v}.csv")
        ax.hist(sc[~sc["genuine"]]["distance"], bins=60, density=True,
                alpha=0.6, label="impostor", color="#e45756")
        ax.hist(sc[sc["genuine"]]["distance"], bins=60, density=True,
                alpha=0.6, label="genuine", color="#4c78a8")
        ax.axvline(thr, color="black", ls="--", label=f"prag čistog sustava ({thr:.2f})")
        ax.set_title(title)
        ax.set_xlabel("Hammingova udaljenost")
    axes[0].set_ylabel("gustoća")
    axes[0].legend()
    fig.tight_layout()

    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/hd_hist.png", dpi=200)
    print("Spremljeno: results/figures/hd_hist.png")
