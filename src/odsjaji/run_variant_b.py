import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

from functools import partial

import pandas as pd

from encode import encode_all, SPLIT_CSV
from glare import add_glare
from detect_glare import remove_glare

# odabrano na val skupu (tune_glare.py)
THRESHOLD = 80
GROW = 2

RADII = [10, 15, 20, 25, 30]


def glare_then_remove(img, path, radius):
    """Doda odsjaj (kao u varijanti A), a zatim ga pronađe i zakrpa."""
    with_glare = add_glare(img, path, radius=radius)
    return remove_glare(with_glare, THRESHOLD, GROW)


def only_remove(img, path):
    """Čista slika bez dodanog odsjaja, samo prolazi kroz krpanje."""
    return remove_glare(img, THRESHOLD, GROW)


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    test = df[df["split"] == "test"]

    # provjera: ne kvari li krpanje slike koje nemaju odsjaj
    print("\n===== B bez odsjaja =====")
    encode_all(test, "templates_B.pkl", transform=only_remove)

    for r in RADII:
        print(f"\n===== B, odsjaj radius {r} =====")
        encode_all(test, f"templates_B_glare{r}.pkl",
                   transform=partial(glare_then_remove, radius=r))