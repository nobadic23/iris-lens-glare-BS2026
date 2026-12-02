import zlib
from pathlib import Path

import cv2
import numpy as np


def add_glare(img, path, n_spots=2, radius=20):
    """
    Doda sintetički odsjaj na sivu sliku oka.
    n_spots - broj mrlja
    radius  - polumjer potpuno bijelog dijela mrlje (u pikselima)
    path    - koristi se da ista slika uvijek dobije isti odsjaj (ponovljivost)
    """
    rng = np.random.default_rng(zlib.crc32(path.encode()))
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    out = img.astype(np.float32)

    for _ in range(n_spots):
        # mrlje stavljamo u središnji dio slike, gdje su zjenica i šarenica
        cx = rng.integers(int(w * 0.3), int(w * 0.7))
        cy = rng.integers(int(h * 0.3), int(h * 0.7))
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        # unutar radiusa = 255, zatim mekani prijelaz na širini od pola radiusa
        spot = 255 * np.clip(1 - (d - radius) / (radius * 0.5), 0, 1)
        out = np.maximum(out, spot)

    return out.astype(np.uint8)


if __name__ == "__main__":
    # Pregled: original i tri jačine odsjaja jedna do druge
    paths = [
        "data/CASIA-Iris-Interval/001/L/S1001L01.jpg",
        "data/CASIA-Iris-Interval/002/L/S1002L01.jpg",
    ]
    rows = []
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        versions = [img] + [add_glare(img, p, radius=r) for r in (10, 20, 30)]
        rows.append(cv2.hconcat(versions))

    Path("results").mkdir(exist_ok=True)
    cv2.imwrite("results/glare_preview.png", cv2.vconcat(rows))
    print("Spremljeno: results/glare_preview.png")