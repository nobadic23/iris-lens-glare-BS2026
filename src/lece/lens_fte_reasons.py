"""Zašto open-iris odbija slike u varijanti C (prvih 100 test slika, cos2)."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import iris
import pandas as pd

from odsjaji import glare_mask
from encode import SPLIT_CSV, EYE_SIDE
from lens_geometry import get_geometry
from lens_gen import add_lens
from lens_lbp import load_ref
from lens import detect_lens_regions, THRESHOLD

if __name__ == "__main__":
    ref = load_ref()
    test = pd.read_csv(SPLIT_CSV).query("split == 'test'").head(100)
    pipeline = glare_mask.make_pipeline()
    reasons = Counter()
    for row in test.itertuples():
        geom = get_geometry(row.path)
        img = add_lens(cv2.imread(row.path, cv2.IMREAD_GRAYSCALE), row.path, "cos2", geom)
        glare_mask.CURRENT_MASK = detect_lens_regions(img, geom, ref, THRESHOLD)
        out = pipeline.estimate(iris.IRImage(img_data=img, image_id=row.path, eye_side=EYE_SIDE[row.eye]))
        if out["error"]:
            reasons[f"{out['error']['error_type']}: {out['error']['message'][:90]}"] += 1
    for r, c in reasons.most_common():
        print(c, r)