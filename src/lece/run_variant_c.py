"""
Varijanta C: dodaj leću, pronađi je detektorom i izuzmi pronađeno područje iz usporedbe.
'none' = čiste slike kroz isti postupak (pokazuje cijenu lažnih alarma).

"""
import sys
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from odsjaji import glare_mask
from encode import encode_one, SPLIT_CSV, CACHE_DIR
from lens_geometry import get_geometry
from lens_gen import add_lens
from lens_lbp import load_ref
from lens import detect_lens_regions, THRESHOLD

KINDS = ["none", "cos1", "cos2", "cos3"]
REF = load_ref()


def lens_then_mask(img, path, kind):
    """Doda leću (osim za 'none'), pronađe je i postavi masku za open-iris."""
    geom = get_geometry(path)
    if kind != "none":
        img = add_lens(img, path, kind, geom)
    glare_mask.CURRENT_MASK = detect_lens_regions(img, geom, REF, THRESHOLD)
    return img


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    pipeline = glare_mask.make_pipeline()

    for kind in KINDS:
        name = f"C_{kind}"
        print(f"\n===== {name} =====")
        templates = {}
        for i, row in enumerate(test.itertuples(), start=1):
            templates[row.path] = encode_one(
                pipeline, row.path, row.eye,
                transform=lambda img, path, k=kind: lens_then_mask(img, path, k))
            if i % 50 == 0:
                print(f"{i}/{len(test)} slika obrađeno")

        with open(CACHE_DIR / f"templates_{name}.pkl", "wb") as f:
            pickle.dump(templates, f)
        failed = sum(t is None for t in templates.values())
        print(f"Neuspješno (FTE): {failed} ({failed / len(templates):.1%})")