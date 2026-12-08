"""
Sažetak svih varijanti s lećom + impostor analiza uz fiksni prag čistog sustava.

"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from encode import SPLIT_CSV
from evaluate import compute_metrics, load_templates, CACHE_DIR

VARIANTS = ["A", "A_cos1", "A_cos2", "A_cos3",
            "C_none", "C_cos1", "C_cos2", "C_cos3"]

if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    n = test.groupby("identity").size()
    total_genuine = int((n * (n - 1) // 2).sum())

    # prag čistog sustava (EER prag varijante A): što se dogodi kad ga ne mijenjamo
    thr = compute_metrics(pd.read_csv(CACHE_DIR / "scores_A.csv"))["EER prag (HD)"]
    print(f"Fiksni prag (EER prag varijante A): {thr:.4f}\n")

    rows = []
    for v in VARIANTS:
        scores = pd.read_csv(CACHE_DIR / f"scores_{v}.csv")
        templates = load_templates(v)
        fte = sum(t is None for t in templates.values()) / len(templates)
        gen = scores[scores["genuine"]]["distance"]
        imp = scores[~scores["genuine"]]["distance"]
        m = compute_metrics(scores)
        rows.append({
            "varijanta": v,
            "FTE": fte,
            "EER": m["EER"],
            "HD_genuine": gen.mean(),
            "HD_impostor": imp.mean(),
            "FMR@prag_A": (imp <= thr).mean(),
            "FNMR@prag_A": (gen > thr).mean(),
            "prepoznato_od_svih": (gen <= thr).sum() / total_genuine,
        })

    res = pd.DataFrame(rows)
    res.to_csv("results/lens_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print("\nSpremljeno: results/lens_summary.csv")