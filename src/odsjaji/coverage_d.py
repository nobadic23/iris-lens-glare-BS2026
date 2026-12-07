import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

import cv2
import numpy as np
import pandas as pd
import iris

from encode import SPLIT_CSV, EYE_SIDE
from glare import add_glare
from detect_glare import detect_glare
from run_variant_b import THRESHOLD, GROW

RADII = [0, 10, 15, 20, 25, 30]  # 0 = slike bez dodanog odsjaja


def iris_ring(geometry, shape):
    """Maska šarenice: unutar ruba šarenice, a izvan zjenice."""
    ring = np.zeros(shape, np.uint8)
    cv2.fillPoly(ring, [geometry.iris_array.astype(np.int32)], 1)
    cv2.fillPoly(ring, [geometry.pupil_array.astype(np.int32)], 0)
    return ring.astype(bool)


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    pipeline = iris.IRISPipeline()

    rows = []
    for r in RADII:
        print(f"\n===== radius {r} =====")
        for i, row in enumerate(test.itertuples(), start=1):
            img = cv2.imread(row.path, cv2.IMREAD_GRAYSCALE)
            if r > 0:
                img = add_glare(img, row.path, radius=r)

            # isto kao u varijanti B: pronađi odsjaj i zakrpaj ga
            mask = detect_glare(img, THRESHOLD, GROW).astype(bool)
            fixed = cv2.inpaint(img, mask.astype(np.uint8), 5, cv2.INPAINT_TELEA) if mask.any() else img

            # gdje je šarenica (granice koje open-iris pronađe na zakrpanoj slici)
            pipeline.estimate(iris.IRImage(img_data=fixed, image_id=row.path,
                                           eye_side=EYE_SIDE[row.eye]))
            geometry = pipeline.call_trace.get("geometry_estimation")

            if geometry is None:
                coverage = np.nan  # šarenica nije pronađena (to je ionako FTE)
            else:
                ring = iris_ring(geometry, img.shape)
                coverage = (mask & ring).sum() / max(ring.sum(), 1)

            rows.append({"path": row.path, "radius": r, "coverage": coverage})
            if i % 50 == 0:
                print(f"{i}/{len(test)} slika obrađeno")

    pd.DataFrame(rows).to_csv("results/glare_coverage.csv", index=False)
    print("\nSpremljeno: results/glare_coverage.csv")