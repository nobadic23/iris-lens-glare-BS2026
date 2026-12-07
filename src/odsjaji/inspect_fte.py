import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import iris

from encode import SPLIT_CSV, CACHE_DIR, EYE_SIDE
from glare import add_glare

N_EXAMPLES = 6  # koliko primjera prikazati


def failed(variant):
    """Skup slika koje se nisu uspjele kodirati."""
    with open(CACHE_DIR / f"templates_{variant}.pkl", "rb") as f:
        templates = pickle.load(f)
    return {p for p, t in templates.items() if t is None}


def run(pipeline, img, path, eye):
    """Pokrene open-iris i vrati rezultat i pronađene rubove zjenice i šarenice."""
    out = pipeline.estimate(
        iris.IRImage(img_data=img, image_id=path, eye_side=EYE_SIDE[eye])
    )
    return out, pipeline.call_trace.get("geometry_estimation")


def draw(img, geometry, label):
    """Na sliku nacrta rub zjenice (zeleno) i rub šarenice (žuto) te natpis."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if geometry is not None:
        for arr, color in [(geometry.pupil_array, (0, 255, 0)),
                           (geometry.iris_array, (0, 200, 255))]:
            pts = arr.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], True, color, 1)
    cv2.putText(out, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)
    return out


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    eye_of = dict(zip(df["path"], df["eye"]))

    # slike koje su propale kod r = 15, a prošle kod r = 20
    cases = sorted(failed("A_glare15") - failed("A_glare20"))
    print(f"Propale kod r=15, a prošle kod r=20: {len(cases)} slika")

    pipeline = iris.IRISPipeline()
    rows = []
    for path in cases[:N_EXAMPLES]:
        eye = eye_of[path]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        # pravi rubovi s čiste slike, crtamo ih na sve tri verzije
        _, geometry = run(pipeline, img, path, eye)

        img15 = add_glare(img, path, radius=15)
        img20 = add_glare(img, path, radius=20)
        out15, _ = run(pipeline, img15, path, eye)
        if out15["error"]:
            print(f"{path}\n   razlog (r=15): {out15['error']['error_type']}: "
                  f"{out15['error']['message']}")

        rows.append(cv2.hconcat([
            draw(img, geometry, "original"),
            draw(img15, geometry, "r=15 PROPALO"),
            draw(img20, geometry, "r=20 PROSLO"),
        ]))

    Path("results").mkdir(exist_ok=True)
    cv2.imwrite("results/fte_15_vs_20.png", cv2.vconcat(rows))
    print("Spremljeno: results/fte_15_vs_20.png")