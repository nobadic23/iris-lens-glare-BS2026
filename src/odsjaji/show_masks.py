import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

import cv2
import numpy as np
import iris

from encode import EYE_SIDE
from glare import add_glare
from inspect_fte import failed, N_EXAMPLES
import pandas as pd
from encode import SPLIT_CSV


def get_mask(pipeline, img, path, eye):
    """Vrati kako je program obojio sliku (zjenica, šarenica, oko)."""
    pipeline.estimate(iris.IRImage(img_data=img, image_id=path, eye_side=EYE_SIDE[eye]))
    result = pipeline.call_trace.get("segmentation_binarization")
    return None if result is None else result[0]


def pieces(mask):
    """
    Na koliko odvojenih komada je područje razlomljeno, brojano kao u open-irisu:
    vanjski obrisi (cv2.findContours), a komadi manji od 3 % površine
    najvećeg komada se zanemaruju (filter_polygon_areas, rel_tr = 0.03).
    """
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8),
                                           cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0
    outer = [contours[i] for i in np.flatnonzero(hierarchy[..., 3] == -1)]
    areas = np.array([cv2.contourArea(c) if len(c) > 2 else 1.0 for c in outer])
    return int(np.sum((areas > 0) & (areas / areas.max() > 0.03)))


def draw(img, m, label):
    """Oboji: zjenica crveno, šarenica zeleno, ostatak oka plavo + broj komada."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR).astype(np.float32)
    for region, color in [(m.eyeball_mask, (255, 0, 0)),
                          (m.iris_mask, (0, 255, 0)),
                          (m.pupil_mask, (0, 0, 255))]:
        r = region.astype(bool)
        out[r] = 0.5 * out[r] + 0.5 * np.array(color)
    out = out.astype(np.uint8)

    lines = [label,
             f"zjenica: {pieces(m.pupil_mask)} kom.",
             f"sarenica: {pieces(m.filled_iris_mask)} kom.",
             f"oko: {pieces(m.filled_eyeball_mask)} kom."]
    for i, text in enumerate(lines):
        cv2.putText(out, text, (8, 22 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 2)
    return out


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    eye_of = dict(zip(df["path"], df["eye"]))
    cases = sorted(failed("A_glare15") - failed("A_glare20"))

    pipeline = iris.IRISPipeline()
    rows = []
    for path in cases[:N_EXAMPLES]:
        eye = eye_of[path]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img15 = add_glare(img, path, radius=15)
        img20 = add_glare(img, path, radius=20)
        rows.append(cv2.hconcat([
            draw(img15, get_mask(pipeline, img15, path, eye), "r=15 PROPALO"),
            draw(img20, get_mask(pipeline, img20, path, eye), "r=20 PROSLO"),
        ]))

    cv2.imwrite("results/maske_15_vs_20.png", cv2.vconcat(rows))
    print("Spremljeno: results/maske_15_vs_20.png")