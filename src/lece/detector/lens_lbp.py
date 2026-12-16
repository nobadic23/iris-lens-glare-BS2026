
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


import numpy as np
from skimage.feature import local_binary_pattern

from encode import CACHE_DIR

N_SECT, N_RING = 16, 2          # ćelije: sektori x prstenovi
P, R = 16, 2                  # LBP parametri
N_BINS = P + 2                  # 'uniform' LBP daje P+2 vrijednosti
N_CELLS = N_SECT * N_RING
# ćelije kapaka (gore i dolje) isključujemo iz detekcije i podešavanja
EYELID_SECT = {3, 4, 11, 12}
USE_CELLS = np.array([c for c in range(N_CELLS) if c % N_SECT not in EYELID_SECT])
REF_PKL = CACHE_DIR / "lbp_ref.pkl"


def cell_labels(geom, shape):
    """Za svaki piksel: indeks ćelije (prsten * N_SECT + sektor) ili -1 izvan šarenice."""
    px, py, pr, ix, iy, ir = geom
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - ix, yy - iy)
    theta = np.arctan2(yy - iy, xx - ix) % (2 * np.pi)
    inner, outer = pr * 1.3, ir * 0.95     # preskoči rub zjenice i rub šarenice
    ring = np.floor((d - inner) / (outer - inner) * N_RING).astype(int)
    sect = np.floor(theta / (2 * np.pi) * N_SECT).astype(int) % N_SECT
    valid = (d >= inner) & (d < outer)
    return np.where(valid, ring * N_SECT + sect, -1)


def cell_hists(img, geom):
    """Normalizirani LBP histogram za svaku ćeliju: oblik (N_CELLS, N_BINS)."""
    lbp = local_binary_pattern(img, P, R, "uniform").astype(int)
    lab = cell_labels(geom, img.shape)
    v = lab >= 0
    H = np.bincount(lab[v] * N_BINS + lbp[v],
                    minlength=N_CELLS * N_BINS).reshape(N_CELLS, N_BINS).astype(np.float64)
    H /= np.maximum(H.sum(axis=1, keepdims=True), 1)
    return H, lab


def chi2(a, b, eps=1e-10):
    return 0.5 * ((a - b) ** 2 / (a + b + eps)).sum(axis=1)


def load_ref():
    with open(REF_PKL, "rb") as f:
        return pickle.load(f)


def cell_scores(img, geom, ref):
    """Vraca udaljenost svake ćelije od referentnog histograma + oznake ćelija."""
    H, lab = cell_hists(img, geom)
    return chi2(H, ref), lab
