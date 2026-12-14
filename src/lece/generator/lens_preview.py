"""Pregled sintetičkih leća: results/lens_preview.png"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ (za import lece.*)

import cv2
import iris

from lece.generator.lens_geometry import get_geometry, estimate_geometry, FALLBACK
from lece.generator.lens_gen import add_lens, KINDS

PATHS = ["data/CASIA-Iris-Interval/001/L/S1001L01.jpg",
         "data/CASIA-Iris-Interval/002/L/S1002L01.jpg"]

if __name__ == "__main__":
    pipeline = None
    rows = []
    for p in PATHS:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        geom = get_geometry(p)
        if geom is FALLBACK:                   # nema cachea, izračunaj samo za ovu sliku
            pipeline = pipeline or iris.IRISPipeline()
            geom = estimate_geometry(pipeline, img, p) or FALLBACK
        rows.append(cv2.hconcat([img] + [add_lens(img, p, k, geom) for k in KINDS]))
    Path("results").mkdir(exist_ok=True)
    cv2.imwrite("results/lens_preview.png", cv2.vconcat(rows))
    print("Spremljeno: results/lens_preview.png  (original, clear, rim, cos1, cos2, cos3)")