from functools import partial

import pandas as pd

from encode import encode_all, SPLIT_CSV
from glare import add_glare

RADII = [10, 20, 30]

if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]

    for r in RADII:
        print(f"\n===== Odsjaj radius {r} =====")
        encode_all(test, f"templates_A_glare{r}.pkl",
                   transform=partial(add_glare, radius=r))