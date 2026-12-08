"""
Računa prosječni LBP histogram čistih slika iz train skupa.

"""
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

import pickle
from pathlib import Path


import cv2
import numpy as np
import pandas as pd

from encode import SPLIT_CSV
from lece.generator.lens_geometry import get_geometry, FALLBACK
from lens_lbp import N_CELLS, N_BINS, REF_PKL, cell_hists


def fit():
    df = pd.read_csv(SPLIT_CSV)
    train = df[df["split"] == "train"]
    acc, n = np.zeros((N_CELLS, N_BINS)), 0
    for i, row in enumerate(train.itertuples(), start=1):
        geom = get_geometry(row.path)
        if geom is FALLBACK:
            continue
        img = cv2.imread(row.path, cv2.IMREAD_GRAYSCALE)
        acc += cell_hists(img, geom)[0]
        n += 1
        if i % 100 == 0:
            print(f"{i}/{len(train)} slika obrađeno")
    ref = acc / n
    with open(REF_PKL, "wb") as f:
        pickle.dump(ref, f)
    print(f"Spremljeno: {REF_PKL} (slika: {n})")


if __name__ == "__main__":
    fit()
