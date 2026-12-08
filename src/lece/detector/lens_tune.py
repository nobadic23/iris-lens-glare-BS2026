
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


import cv2
import numpy as np
import pandas as pd

from encode import SPLIT_CSV
from lece.generator.lens_geometry import get_geometry, FALLBACK
from lece.generator.lens_gen import add_lens, lens_truth, KINDS
from lens_lbp import N_CELLS, load_ref, cell_scores
from lens_lbp import N_CELLS, USE_CELLS, load_ref, cell_scores

def tune():
    ref = load_ref()
    df = pd.read_csv(SPLIT_CSV)
    val = df[df["split"] == "val"]
    clean, lens = [], {k: [] for k in KINDS}   # lens[k] = ocjene ćelija koje leća prekriva
    for i, row in enumerate(val.itertuples(), start=1):
        p = row.path
        geom = get_geometry(p)
        if geom is FALLBACK:
            continue
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        s, lab = cell_scores(img, geom, ref)
        clean.append(s[USE_CELLS])
        v = lab >= 0
        cnt = np.maximum(np.bincount(lab[v], minlength=N_CELLS), 1)
        for k in KINDS:
            L = add_lens(img, p, k, geom)
            s2, _ = cell_scores(L, geom, ref)
            frac = np.bincount(lab[v], weights=lens_truth(img, L)[v], minlength=N_CELLS) / cnt
            keep = np.zeros(N_CELLS, bool)
            keep[USE_CELLS] = True
            lens[k].append(s2[(frac > 0.5) & keep])
        if i % 50 == 0:
            print(f"{i}/{len(val)} slika obrađeno")

    clean = np.concatenate(clean)
    rows = []
    for q in (90, 95, 99):
        thr = np.percentile(clean, q)
        row = {"prag": round(float(thr), 4), "FPR_ciste": round(100 - q, 1)}
        for k in KINDS:
            sc = np.concatenate(lens[k]) if lens[k] else np.array([])
            row[f"TPR_{k}"] = round(float((sc > thr).mean()), 3) if len(sc) else np.nan
        rows.append(row)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    tune()
