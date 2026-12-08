"""
Varijanta A s lećom: leća se doda, a open-iris radi kao obično (bez maskiranja).

"""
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

from pathlib import Path


import pandas as pd

from encode import encode_all, SPLIT_CSV
from lece.generator.lens_gen import make_transform

KINDS = ["cos1", "cos2", "cos3"]

if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]
    for kind in KINDS:
        print(f"\n===== A_{kind} =====")
        encode_all(test, f"templates_A_{kind}.pkl", transform=make_transform(kind))
