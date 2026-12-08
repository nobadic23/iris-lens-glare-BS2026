
import sys
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from encode import SPLIT_CSV, CACHE_DIR
from lens_geometry import get_geometry, FALLBACK
from lens_gen import add_lens, KINDS
from lens_lbp import USE_CELLS, load_ref, cell_scores

CLASSES = ["none"] + KINDS
FEAT_PKL = CACHE_DIR / "lens_features.pkl"


def features(img, geom, ref):
    s, _ = cell_scores(img, geom, ref)
    s = s[USE_CELLS]
    return np.concatenate([s, [s.mean(), s.max(), np.median(s)]])


def load_features():
    with open(FEAT_PKL, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    ref = load_ref()
    df = pd.read_csv(SPLIT_CSV)
    feats = {}                                   # (path, vrsta) -> vektor značajki
    for i, row in enumerate(df.itertuples(), start=1):
        geom = get_geometry(row.path)
        if geom is FALLBACK:
            continue
        img = cv2.imread(row.path, cv2.IMREAD_GRAYSCALE)
        for kind in CLASSES:
            im = img if kind == "none" else add_lens(img, row.path, kind, geom)
            feats[(row.path, kind)] = features(im, geom, ref)
        if i % 100 == 0:
            print(f"{i}/{len(df)} slika obrađeno")
    with open(FEAT_PKL, "wb") as f:
        pickle.dump(feats, f)
    print(f"Spremljeno: {FEAT_PKL} ({len(feats)} primjera)")