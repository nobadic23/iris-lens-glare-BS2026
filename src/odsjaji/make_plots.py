import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from encode import SPLIT_CSV
from evaluate import compute_metrics, load_templates, CACHE_DIR

OUT = Path("results/figures")
RADII = [0, 10, 15, 20, 25, 30]

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"   # boje serija
TEXT, GRID = "#191919", "#e6e6e6"

# varijanta: (boja, oznaka točke, stil linije, naziv u legendi)
VARIANTS = {
    "A":  (BLUE,   "o", "-",  "A: bez popravka"),
    "M":  (AQUA,   "^", "--", "M: samo maskiranje"),
    "B":  (ORANGE, "s", "-",  "B: popunjavanje"),
    "BM": (YELLOW, "D", "-",  "BM: popunjavanje + maskiranje"),
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#999999", "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def name(prefix, r, n=None):
    """A, A_glare10, BM_glare20, A_glare20_n3 ..."""
    base = prefix if r == 0 else f"{prefix}_glare{r}"
    return base if n in (None, 2) else f"{base}_n{n}"


def scores_of(variant):
    s = pd.read_csv(CACHE_DIR / f"scores_{variant}.csv")
    return s[s["genuine"]]["distance"].values, s[~s["genuine"]]["distance"].values, s


def summary(variant, total_genuine):
    """FTE, EER, FNMR@FMR=0,1 % i udio prepoznatih od svih mogućih genuine parova."""
    templates = load_templates(variant)
    fte = sum(t is None for t in templates.values()) / len(templates)
    gen, imp, scores = scores_of(variant)
    m = compute_metrics(scores)
    thr = np.quantile(imp, 0.001)
    return {"FTE": fte, "EER": m["EER"], "FNMR": m["FNMR @ FMR=0.1%"],
            "prepoznato": (gen <= thr).sum() / total_genuine}


def det_curve(gen, imp, points=400):
    """FMR i FNMR za niz pragova (za DET krivulju)."""
    thresholds = np.quantile(np.concatenate([gen, imp]), np.linspace(0, 1, points))
    imp_sorted, gen_sorted = np.sort(imp), np.sort(gen)
    fmr = np.searchsorted(imp_sorted, thresholds, side="right") / len(imp)
    fnmr = 1 - np.searchsorted(gen_sorted, thresholds, side="right") / len(gen)
    return fmr, fnmr


def pct_axis(ax, top=None):
    """Os y u postocima, s okruglim koracima (0 %, 10 %, 20 % ...)."""
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, top)


def comma_axis(axis):
    """Decimalni zarez umjesto točke (0,1 umjesto 0.1)."""
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}".replace(".", ",")))


def line_variants(df, col, ylabel, filename, top=None):
    """Linijski graf: sve varijante po veličini odsjaja."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for v, (color, marker, ls, label) in VARIANTS.items():
        d = df[df["varijanta"] == v]
        ax.plot(d["radius"], d[col], color=color, lw=2, ls=ls, marker=marker, ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.set_xticks(RADII, ["bez", "10", "15", "20", "25", "30"])
    ax.set_xlabel("Polumjer odsjaja (px)")
    ax.set_ylabel(ylabel)
    pct_axis(ax, top)
    ax.legend(loc="best", fontsize=9)
    fig.savefig(OUT / filename)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(SPLIT_CSV)
    test = split[split["split"] == "test"]
    n = test.groupby("identity").size()
    total_genuine = int((n * (n - 1) // 2).sum())

    # --- sve varijante po veličini odsjaja ---
    rows = []
    for v in VARIANTS:
        for r in RADII:
            rows.append({"varijanta": v, "radius": r, **summary(name(v, r), total_genuine)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "rezultati_varijante.csv", index=False)
    print(res.round(3).to_string(index=False))

    line_variants(res, "prepoznato", "Prepoznati parovi iste osobe\n(od svih, pri FMR = 0,1%)",
                  "1_prepoznato_varijante.png", top=1.05)
    line_variants(res, "FTE", "Neuspjelo kodiranje (FTE)", "2_FTE_varijante.png")

    # --- broj mrlja (varijanta A, r = 20) ---
    spots = pd.DataFrame([{"mrlje": k, **summary(name("A", 20, k), total_genuine)}
                          for k in (1, 2, 3)])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3), sharey=False)
    for ax, col, title in [(axes[0], "FTE", "Neuspjelo kodiranje (FTE)"),
                           (axes[1], "EER", "Stopa jednake pogreške (EER)")]:
        bars = ax.bar(spots["mrlje"].astype(str), spots[col], color=BLUE, width=0.55)
        ax.bar_label(bars, labels=[f"{v:.1%}".replace(".", ",") for v in spots[col]],
                     padding=3, color=TEXT)
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_xlabel("Broj mrlja (polumjer 20 px)")
        pct_axis(ax, spots[col].max() * 1.25)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "3_broj_mrlja.png")
    plt.close(fig)

    # --- histogrami Hammingove udaljenosti ---
    cases = [("A", "Bez odsjaja"), ("A_glare20", "Odsjaj 20 px, varijanta A"),
             ("BM_glare20", "Odsjaj 20 px, varijanta BM")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    bins = np.linspace(0, 0.6, 61)
    for ax, (v, title) in zip(axes, cases):
        gen, imp, _ = scores_of(v)
        ax.hist(imp, bins=bins, density=True, color=BLUE, alpha=0.75, label="različite osobe")
        ax.hist(gen, bins=bins, density=True, color=ORANGE, alpha=0.75, label="ista osoba")
        thr = np.quantile(imp, 0.001)
        ax.axvline(thr, color=TEXT, lw=1, ls="--")
        ax.set_title(title, fontsize=10, color=TEXT)
        ax.set_xlabel("Hammingova udaljenost")
        comma_axis(ax.xaxis)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Gustoća")
    axes[0].legend(loc="upper left")
    axes[2].annotate("prag pri\nFMR = 0,1%", (thr, axes[2].get_ylim()[1] * 0.8),
                     xytext=(-8, 0), textcoords="offset points", ha="right", color=TEXT,
                     fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "4_histogrami_HD.png")
    plt.close(fig)

    # --- varijanta D: kompromis odbijanja ---
    d = pd.read_csv("results/variant_d.csv")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for r, color, marker in [(20, BLUE, "o"), (25, ORANGE, "s"), (30, AQUA, "^")]:
        x = d[d["radius"] == r].sort_values("max_coverage")
        ax.plot(x["FTE_ukupno"], x["FNMR@FMR0.1%"], color=color, lw=2, marker=marker,
                ms=7, markeredgecolor="white", markeredgewidth=1.5, label=f"odsjaj {r} px")
        last = x.iloc[-1]   # bez odbijanja (= varijanta B)
        ax.annotate("bez odbijanja (B)", (last["FTE_ukupno"], last["FNMR@FMR0.1%"]),
                    xytext=(-4, 6), textcoords="offset points", ha="right",
                    color=TEXT, fontsize=8)
    ax.set_xlabel("Odbijene i neuspjele slike (FTE)")
    ax.set_ylabel("FNMR pri FMR = 0,1%")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    pct_axis(ax, 1.0)
    ax.set_xlim(0, 1)
    ax.legend(loc="lower left")
    fig.savefig(OUT / "5_varijanta_D.png")
    plt.close(fig)

    # --- DET krivulje za odsjaj 10, 20 i 30 px ---
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, r in zip(axes, (10, 20, 30)):
        for v, (color, _, ls, label) in VARIANTS.items():
            gen, imp, _ = scores_of(name(v, r))
            fmr, fnmr = det_curve(gen, imp)
            keep = fmr > 0
            ax.plot(fmr[keep], fnmr[keep], color=color, lw=2, ls=ls, label=label)
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1)
        ax.axvline(0.001, color="#999999", lw=1, ls=":")
        ax.set_title(f"Odsjaj {r} px", fontsize=10, color=TEXT)
        ax.set_xlabel("FMR")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v * 100:g}%".replace(".", ",")))
    pct_axis(axes[0], 1.0)
    axes[0].set_ylabel("FNMR")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "6_DET_krivulje.png")
    plt.close(fig)

    print(f"\nGrafovi spremljeni u {OUT}/")