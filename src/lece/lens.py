
import numpy as np

from lens_lbp import cell_scores, load_ref

THRESHOLD = 0.0407           


def detect_lens_regions(img, geom, ref=None, thr=THRESHOLD):
    """Maska (bool) područja koje izgleda kao leća."""
    ref = load_ref() if ref is None else ref
    s, lab = cell_scores(img, geom, ref)
    return np.isin(lab, np.flatnonzero(s > thr))