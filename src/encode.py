import pickle
from pathlib import Path

import cv2
import pandas as pd
import iris

SPLIT_CSV = "data/split.csv"
CACHE_DIR = Path("results/cache")
EYE_SIDE = {"L": "left", "R": "right"}


def encode_one(pipeline, path, eye, transform=None):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("NE MOGU UČITATI", path)
        return None
    if transform is not None:
        img = transform(img, path)

    out = pipeline.estimate(
        iris.IRImage(img_data=img, image_id=path, eye_side=EYE_SIDE[eye])
    )
    if out["error"]:
        return None
    return out["iris_template"]


def encode_all(rows, out_name, transform=None):
    pipeline = iris.IRISPipeline()
    templates = {}

    for i, row in enumerate(rows.itertuples(), start=1):
        templates[row.path] = encode_one(pipeline, row.path, row.eye, transform)
        if i % 50 == 0:
            print(f"{i}/{len(rows)} slika obrađeno")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_DIR / out_name, "wb") as f:
        pickle.dump(templates, f)

    failed = [p for p, t in templates.items() if t is None]
    print(f"\nUspješno: {len(templates) - len(failed)}")
    print(f"Neuspješno (FTE): {len(failed)} ({len(failed) / len(templates):.1%})")
    for p in failed:
        print("  ", p)
    return templates


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    print(f"Kodiram {len(test)} test slika...")
    encode_all(test, "templates_A.pkl")