import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

import sys
import pickle

import cv2
import pandas as pd
import iris

import glare_mask
from encode import SPLIT_CSV, CACHE_DIR, EYE_SIDE
from glare import add_glare
from detect_glare import detect_glare
from run_variant_b import THRESHOLD, GROW

RADII = [0, 10, 15, 20, 25, 30]  # 0 = slike bez dodanog odsjaja


def encode_one(pipeline, path, eye, radius, inpaint):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if radius > 0:
        img = add_glare(img, path, radius=radius)

    mask = detect_glare(img, THRESHOLD, GROW)
    glare_mask.CURRENT_MASK = mask.astype(bool)      # ovo će se izuzeti iz usporedbe
    if inpaint and mask.any():
        img = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)

    out = pipeline.estimate(iris.IRImage(img_data=img, image_id=path, eye_side=EYE_SIDE[eye]))
    return None if out["error"] else out["iris_template"]


if __name__ == "__main__":
    # M = samo maskiranje, BM = krpanje + maskiranje
    variant = sys.argv[1] if len(sys.argv) > 1 else "BM"
    inpaint = variant == "BM"

    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    pipeline = glare_mask.make_pipeline()

    for r in RADII:
        name = variant if r == 0 else f"{variant}_glare{r}"
        print(f"\n===== {name} =====")
        templates = {}
        for i, row in enumerate(test.itertuples(), start=1):
            templates[row.path] = encode_one(pipeline, row.path, row.eye, r, inpaint)
            if i % 50 == 0:
                print(f"{i}/{len(test)} slika obrađeno")

        with open(CACHE_DIR / f"templates_{name}.pkl", "wb") as f:
            pickle.dump(templates, f)
        failed = sum(t is None for t in templates.values())
        print(f"Neuspješno (FTE): {failed} ({failed / len(templates):.1%})")