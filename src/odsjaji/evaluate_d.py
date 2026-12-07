import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

import numpy as np
import pandas as pd

from encode import SPLIT_CSV
from evaluate import compute_metrics, load_templates, CACHE_DIR

RADII = [0, 10, 15, 20, 25, 30]
# odbij sliku ako odsjaj prekriva više od ovog udjela šarenice (1.01 = ne odbijaj ništa, isto kao B)
MAX_COVERAGE = [0.05, 0.10, 0.15, 0.20, 0.30, 1.01]

if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    n = test.groupby("identity").size()
    total_genuine = int((n * (n - 1) // 2).sum())  # svi mogući parovi iste osobe

    cov = pd.read_csv("results/glare_coverage.csv")
    rows = []
    for r in RADII:
        variant = "B" if r == 0 else f"B_glare{r}"
        templates = load_templates(variant)
        failed = {p for p, t in templates.items() if t is None}
        scores = pd.read_csv(CACHE_DIR / f"scores_{variant}.csv")
        c = cov[cov["radius"] == r].set_index("path")["coverage"]

        for t in MAX_COVERAGE:
            rejected = set(c[c > t].index) - failed
            kept = scores[~scores["path_a"].isin(rejected) & ~scores["path_b"].isin(rejected)]
            gen = kept[kept["genuine"]]["distance"]
            imp = kept[~kept["genuine"]]["distance"]
            if len(gen) == 0:
                continue
            m = compute_metrics(kept)
            thr = np.quantile(imp, 0.001)  # prag pri FMR = 0,1 %
            rows.append({
                "radius": r,
                "max_coverage": t,
                "odbijeno": len(rejected),
                "FTE_ukupno": (len(failed) + len(rejected)) / len(templates),
                "EER": m["EER"],
                "FNMR@FMR0.1%": m["FNMR @ FMR=0.1%"],
                "prepoznato_od_svih": (gen <= thr).sum() / total_genuine,
            })

    res = pd.DataFrame(rows)
    res.to_csv("results/variant_d.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))