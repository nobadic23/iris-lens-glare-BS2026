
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


import pandas as pd

from encode import SPLIT_CSV
from evaluate import compute_metrics, CACHE_DIR

KINDS = ["none", "cos1", "cos2", "cos3"]      # one s kojima smo računali A varijante

if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    n = test.groupby("identity").size()
    total_genuine = int((n * (n - 1) // 2).sum())
    thr = compute_metrics(pd.read_csv(CACHE_DIR / "scores_A.csv"))["EER prag (HD)"]
    pred = pd.read_csv("results/lens_cls_pred.csv")

    rows = []
    for kind in KINDS:
        variant = "A" if kind == "none" else f"A_{kind}"
        scores = pd.read_csv(CACHE_DIR / f"scores_{variant}.csv")
        pk = pred[pred["kind"] == kind]
        rejected = set(pk[pk["pred"] != "none"]["path"])      # slike bez geometrije ostaju
        kept = scores[~scores["path_a"].isin(rejected) & ~scores["path_b"].isin(rejected)]
        gen = kept[kept["genuine"]]["distance"]
        imp = kept[~kept["genuine"]]["distance"]
        rows.append({
            "slike": variant,
            "odbijeno_klasif": len(rejected) / max(len(pk), 1),
            "FMR@prag_A": (imp <= thr).mean() if len(imp) else float("nan"),
            "FNMR@prag_A": (gen > thr).mean() if len(gen) else float("nan"),
            "prepoznato_od_svih": (gen <= thr).sum() / total_genuine,
        })

    res = pd.DataFrame(rows)
    res.to_csv("results/variant_d_lens.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"Fiksni prag: {thr:.4f}\n")
    print(res.round(4).to_string(index=False))
    print("\nSpremljeno: results/variant_d_lens.csv")
