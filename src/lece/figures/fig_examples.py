"""Primjer: original | s lećom | pronađena maska -> results/figures/examples.png"""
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
from lece.generator.lens_gen import add_lens
from lece.detector.lens_lbp import load_ref
from lece.detector.lens import detect_lens_regions, THRESHOLD

KINDS = ["cos1", "cos2", "cos3"]


def label(img, text):
    out = img.copy()
    cv2.putText(out, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return out


if __name__ == "__main__":
    ref = load_ref()
    test = pd.read_csv(SPLIT_CSV).query("split == 'test'")
    path = next(p for p in test["path"] if get_geometry(p) is not FALLBACK)
    geom = get_geometry(path)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    rows = []
    for kind in KINDS:
        lensed = add_lens(img, path, kind, geom)
        mask = detect_lens_regions(lensed, geom, ref, THRESHOLD)
        overlay = cv2.cvtColor(lensed, cv2.COLOR_GRAY2BGR).astype(np.float32)
        overlay[mask] = 0.5 * overlay[mask] + 0.5 * np.array([0, 0, 255])
        rows.append(cv2.hconcat([
            label(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), "original"),
            label(cv2.cvtColor(lensed, cv2.COLOR_GRAY2BGR), kind),
            label(overlay.astype(np.uint8), f"maska {kind}"),
        ]))

    Path("results/figures").mkdir(parents=True, exist_ok=True)
    cv2.imwrite("results/figures/examples.png", cv2.vconcat(rows))
    print("Spremljeno: results/figures/examples.png", path)
    
