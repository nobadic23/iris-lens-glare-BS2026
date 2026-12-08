"""Usporedba varijanti A, C i D -> results/figures/variants.png"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONDS = ["none", "cos1", "cos2", "cos3"]

if __name__ == "__main__":
    s = pd.read_csv("results/lens_summary.csv").set_index("varijanta")
    d = pd.read_csv("results/variant_d_lens.csv").set_index("slike")

    def pick(prefix, col):
        if prefix == "A":
            return [s.loc["A" if c == "none" else f"A_{c}", col] for c in CONDS]
        if prefix == "C":
            return [s.loc[f"C_{c}", col] for c in CONDS]
        key = {"FTE": "odbijeno_klasif", "FMR@prag_A": "FMR@prag_A",
               "prepoznato_od_svih": "prepoznato_od_svih"}[col]
        return [d.loc["A" if c == "none" else f"A_{c}", key] for c in CONDS]

    panels = [("FTE", "FTE / udio odbijenih slika"),
              ("FMR@prag_A", "FMR uz prag čistog sustava"),
              ("prepoznato_od_svih", "Prepoznato od svih genuine parova")]
    colors = {"A": "#999999", "C": "#4c78a8", "D": "#e45756"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(CONDS))
    w = 0.26
    for ax, (col, title) in zip(axes, panels):
        for k, v in enumerate(["A", "C", "D"]):
            vals = np.nan_to_num(np.array(pick(v, col), dtype=float), nan=0.0)
            ax.bar(x + (k - 1) * w, vals, w, label=v, color=colors[v])
        ax.set_xticks(x, ["bez leće", "cos1", "cos2", "cos3"])
        ax.set_title(title)
        ax.set_ylim(0, 1.05 if col != "FMR@prag_A" else None)
    axes[0].legend(title="varijanta")
    fig.suptitle("A = bez obrade, C = maskiranje leće, D = odbijanje slike "
                 "(za D: nema preostalih parova prikazano kao 0)", fontsize=10)
    fig.tight_layout()

    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/variants.png", dpi=200)
    print("Spremljeno: results/figures/variants.png")