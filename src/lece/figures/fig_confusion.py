"""Matrica zabune klasifikatora leća -> results/figures/confusion.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __name__ == "__main__":
    cm = pd.read_csv("results/lens_confusion.csv", index_col=0)
    labels = [c.replace("pred_", "") for c in cm.columns]
    counts = cm.values
    share = counts / counts.sum(axis=1, keepdims=True)   # boja = udio u retku

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predviđena vrsta")
    ax.set_ylabel("prava vrsta")
    ax.set_title("Matrica zabune (test skup)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, counts[i, j], ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black")
    fig.colorbar(im, label="udio u retku")
    fig.tight_layout()

    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/confusion.png", dpi=200)
    print("Spremljeno: results/figures/confusion.png")