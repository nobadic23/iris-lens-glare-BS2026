"""
Računa prosječni LBP histogram čistih slika iz train skupa.

"""
import sys
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from encode import SPLIT_CSV
from lens_geometry import get_geometry, FALLBACK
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