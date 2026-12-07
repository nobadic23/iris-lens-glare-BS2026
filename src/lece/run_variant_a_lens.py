"""
Varijanta A s lećom: leća se doda, a open-iris radi kao obično (bez maskiranja).

"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from encode import encode_all, SPLIT_CSV
from lens_gen import make_transform

KINDS = ["cos1", "cos2", "cos3"]

if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    for kind in KINDS:
        print(f"\n===== A_{kind} =====")
        encode_all(test, f"templates_A_{kind}.pkl", transform=make_transform(kind))