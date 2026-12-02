import sys
import pickle
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import iris
from sklearn.metrics import roc_curve

SPLIT_CSV = "data/split.csv"
CACHE_DIR = Path("results/cache")


def load_templates(variant):
    with open(CACHE_DIR / f"templates_{variant}.pkl", "rb") as f:
        return pickle.load(f)


def compute_scores(templates, identity_of):
    matcher = iris.HammingDistanceMatcher()
    ok = [p for p, t in templates.items() if t is not None]
    pairs = list(combinations(ok, 2))
    print(f"Uspoređujem {len(pairs)} parova...")

    rows = []
    for k, (a, b) in enumerate(pairs, start=1):
        dist = matcher.run(templates[a], templates[b])
        genuine = identity_of[a] == identity_of[b]
        rows.append((a, b, dist, genuine))
        if k % 10000 == 0:
            print(f"{k}/{len(pairs)} parova")

    return pd.DataFrame(rows, columns=["path_a", "path_b", "distance", "genuine"])


def compute_metrics(scores):
    y = scores["genuine"].astype(int)
    s = -scores["distance"]          # manja udaljenost = sličnije, pa okrećemo predznak
    fmr, tpr, thr = roc_curve(y, s)
    fnmr = 1 - tpr

    i = np.argmin(np.abs(fmr - fnmr))
    eer = (fmr[i] + fnmr[i]) / 2
    eer_threshold = -thr[i]

    def fnmr_at(target_fmr):
        idx = np.searchsorted(fmr, target_fmr, side="right") - 1
        return fnmr[idx]

    return {
        "EER": eer,
        "EER prag (HD)": eer_threshold,
        "FNMR @ FMR=1%": fnmr_at(0.01),
        "FNMR @ FMR=0.1%": fnmr_at(0.001),
    }


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else "A"

    df = pd.read_csv(SPLIT_CSV)
    identity_of = dict(zip(df["path"], df["identity"]))

    templates = load_templates(variant)
    n_fail = sum(t is None for t in templates.values())

    scores = compute_scores(templates, identity_of)
    scores.to_csv(CACHE_DIR / f"scores_{variant}.csv", index=False)

    gen = scores[scores["genuine"]]["distance"]
    imp = scores[~scores["genuine"]]["distance"]

    print(f"\n=== Varijanta {variant} ===")
    print(f"FTE: {n_fail}/{len(templates)} ({n_fail / len(templates):.2%})")
    print(f"Genuine parova:  {len(gen)}  (prosj. HD {gen.mean():.3f})")
    print(f"Impostor parova: {len(imp)}  (prosj. HD {imp.mean():.3f})")
    for name, val in compute_metrics(scores).items():
        print(f"{name}: {val:.4f}")