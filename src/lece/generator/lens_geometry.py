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


import cv2
import pandas as pd
import iris

from encode import SPLIT_CSV, CACHE_DIR, EYE_SIDE

GEOMETRY_PKL = CACHE_DIR / "geometry.pkl"
# (px, py, pr, ix, iy, ir): zadano kad geometrija nije pronađena
FALLBACK = (160.0, 140.0, 35.0, 160.0, 140.0, 100.0)


def _circle(arr):
    """Krug kroz točke ruba: središte = prosjek, polumjer = prosječna udaljenost."""
    c = arr.mean(axis=0)
    r = ((arr - c) ** 2).sum(axis=1) ** 0.5
    return float(c[0]), float(c[1]), float(r.mean())


def estimate_geometry(pipeline, img, path):
    """(px, py, pr, ix, iy, ir) zjenice i šarenice ili None ako open-iris ne uspije."""
    eye = Path(path).parent.name  # L ili R
    pipeline.estimate(iris.IRImage(img_data=img, image_id=path, eye_side=EYE_SIDE[eye]))
    g = pipeline.call_trace.get("geometry_estimation")
    if g is None:
        return None
    return _circle(g.pupil_array) + _circle(g.iris_array)


def compute_geometry(splits=("val", "test")):
    df = pd.read_csv(SPLIT_CSV)
    rows = df[df["split"].isin(splits)]
    pipeline = iris.IRISPipeline()
    geom = {}
    for i, row in enumerate(rows.itertuples(), start=1):
        img = cv2.imread(row.path, cv2.IMREAD_GRAYSCALE)
        geom[row.path] = estimate_geometry(pipeline, img, row.path)
        if i % 50 == 0:
            print(f"{i}/{len(rows)} slika obrađeno")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(GEOMETRY_PKL, "wb") as f:
        pickle.dump(geom, f)
    missing = sum(v is None for v in geom.values())
    print(f"Spremljeno: {GEOMETRY_PKL} (bez geometrije: {missing})")


_GEOM = None


def get_geometry(path):
    """Geometrija iz cachea; ako je nema, FALLBACK."""
    global _GEOM
    if _GEOM is None:
        if GEOMETRY_PKL.exists():
            with open(GEOMETRY_PKL, "rb") as f:
                _GEOM = pickle.load(f)
        else:
            _GEOM = {}
    return _GEOM.get(path) or FALLBACK


if __name__ == "__main__":
    compute_geometry(("train", "val", "test") if "all" in sys.argv else ("val", "test"))
