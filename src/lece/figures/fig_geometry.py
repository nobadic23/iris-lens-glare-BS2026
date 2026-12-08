import sys
import pickle
from pathlib import Path

# Postavljanje putanja
_src = Path(__file__).resolve()

while _src.name != "src":
    _src = _src.parent

sys.path.insert(0, str(_src))
sys.path.insert(0, str(_src / "lece" / "generator"))

import cv2
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from encode import SPLIT_CSV
from lece.generator.lens_geometry import GEOMETRY_PKL

OUTPUT = _src.parent / "results" / "figures" / "geometry.png"


def main():
    # Ucitavanje spremljene geometrije
    with open(GEOMETRY_PKL, "rb") as f:
        geometry = pickle.load(f)

    df = pd.read_csv(SPLIT_CSV)

    # Odabir slike iz testnog skupa
    paths = [
        path for path in df[df["split"] == "test"]["path"]
        if geometry.get(path) is not None
    ]

    if not paths:
        raise RuntimeError("Nema slika s valjanom geometrijom.")

    path = paths[0]
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise RuntimeError(f"Slika nije dostupna: {path}")

    px, py, pr, ix, iy, ir = geometry[path]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # Izvorna slika
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Izvorna slika")
    axes[0].axis("off")

    # Prikaz izracunate geometrije
    ax = axes[1]
    ax.imshow(img, cmap="gray")
    ax.set_title("Određena geometrija")

    ax.add_patch(Circle(
        (px, py), pr,
        fill=False,
        color="red",
        linewidth=1.8,
        label="Granica zjenice"
    ))

    ax.add_patch(Circle(
        (ix, iy), ir,
        fill=False,
        color="deepskyblue",
        linewidth=1.8,
        label="Granica šarenice"
    ))

    ax.scatter(px, py, color="red", marker="+", s=100)
    ax.scatter(ix, iy, color="deepskyblue", marker="x", s=80)

    # Polumjer zjenice
    ax.plot(
        [px, px + pr], [py, py],
        color="red", linewidth=1.5
    )

    ax.text(
        px + pr / 2, py - 5,
        r"$r_p$", color="red", fontsize=12
    )

    # Polumjer sarenice
    ax.plot(
        [ix, ix], [iy, iy - ir],
        color="deepskyblue", linewidth=1.5
    )

    ax.text(
        ix + 5, iy - ir / 2,
        r"$r_i$", color="deepskyblue", fontsize=12
    )

    ax.legend(loc="lower center", fontsize=9)
    ax.axis("off")

    plt.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Slika: {path}")
    print(f"Središte zjenice: ({px:.2f}, {py:.2f})")
    print(f"Polumjer zjenice: {pr:.2f} px")
    print(f"Središte šarenice: ({ix:.2f}, {iy:.2f})")
    print(f"Polumjer šarenice: {ir:.2f} px")
    print(f"Spremljeno: {OUTPUT}")


if __name__ == "__main__":
    main()