import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

from functools import partial

import pandas as pd

from encode import encode_all, SPLIT_CSV
from glare import add_glare

# Svaki pokus: (radius, broj mrlja)
# Već napravljeno: (10, 2), (20, 2), (30, 2)
EXPERIMENTS = [
    (15, 2),  # nova veličina mrlje
    (25, 2),  # nova veličina mrlje
    (20, 1),  # jedna mrlja
    (20, 3),  # tri mrlje
]


def variant_name(radius, n_spots):
    """Ime varijante, npr. A_glare20 (2 mrlje) ili A_glare20_n3 (3 mrlje)."""
    if n_spots == 2:
        return f"A_glare{radius}"
    return f"A_glare{radius}_n{n_spots}"


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]

    for r, n in EXPERIMENTS:
        name = variant_name(r, n)
        print(f"\n===== {name}: radius {r}, mrlja {n} =====")
        encode_all(test, f"templates_{name}.pkl",
                   transform=partial(add_glare, radius=r, n_spots=n))