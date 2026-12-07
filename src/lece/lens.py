
import numpy as np

from lens_lbp import cell_scores, load_ref
from lens_lbp import cell_scores, load_ref, USE_CELLS

THRESHOLD = 0.0628              # FPR 5 % na čistim val slikama (lens_tune.py)           


def detect_lens_regions(img, geom, ref=None, thr=THRESHOLD):
    """Maska (bool) područja koje izgleda kao leća (kapci se ne ocjenjuju)."""
    ref = load_ref() if ref is None else ref
    s, lab = cell_scores(img, geom, ref)
    hit = np.zeros(len(s), bool)
    hit[USE_CELLS] = s[USE_CELLS] > thr
    return np.isin(lab, np.flatnonzero(hit))