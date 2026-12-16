"""
Sintetičke kontaktne leće.
Vrste leća:
  clear - prozirna meka leća: blago zamućenje + jedva vidljiv rub na bjeloočnici
  rim   - prozirna leća s vidljivim kružnim rubom unutar šarenice
  cos1, cos2, cos3 - kozmetička leća s otisnutim uzorkom, sve veće neprozirnosti
"""
import zlib

import cv2
import numpy as np

from lece.generator.lens_geometry import get_geometry

PATTERN_SEED = 7            # isti uzorak leće za sve slike
PH, PW = 64, 360            # uzorak u polarnim koordinatama: radijus x kut
ALPHA = {"cos1": 0.45, "cos2": 0.70, "cos3": 0.90}   # neprozirnost otisnutog uzorka
KINDS = ["clear", "rim", "cos1", "cos2", "cos3"]


def _norm(x):
    return cv2.normalize(x, None, 0, 1, cv2.NORM_MINMAX)


def make_pattern():
    """
    Stvaramo teksturu koja će predstavljati otisnuti uzorak kozmetičke leće
    - Najprije generiramo matricu slučajnih vrijednosti dimenzija 64 × 360. 
    - Zatim dodajemo radikalne niti i sitne točke kako bismo stvorili efekt otisnutog uzorka.
    - Na kraju kombiniramo te elemente i normaliziramo rezultat kako bismo dobili konačnu teksturu leće.
    """
    rng = np.random.default_rng(PATTERN_SEED)
    fibres = _norm(cv2.GaussianBlur(rng.random((PH, PW)).astype(np.float32),
                                    (0, 0), sigmaX=2, sigmaY=14))
    dots = np.zeros((PH, PW), np.float32)
    for _ in range(350):
        cv2.circle(dots, (int(rng.integers(0, PW)), int(rng.integers(0, PH))),
                   int(rng.integers(1, 3)), 1.0, -1)
    dots = _norm(cv2.GaussianBlur(dots, (0, 0), 0.8))
    return 25 + 150 * _norm(0.6 * fibres + 0.4 * dots)


PATTERN = make_pattern()


def add_lens(img, path, kind="cos2", geom=None):
    """Doda sintetičku leću na sivu sliku (uint8). Ista slika uvijek dobije istu leću."""
    px, py, pr, ix, iy, ir = geom or get_geometry(path)
    h, w = img.shape
    rng = np.random.default_rng(zlib.crc32(path.encode()))
    # leća nikad nije savršeno centrirana ni jednako zakrenuta
    cx = ix + rng.uniform(-4, 4)
    cy = iy + rng.uniform(-4, 4)
    rot = rng.uniform(0, 2 * np.pi)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy)
    base = img.astype(np.float32)

    if kind in ("clear", "rim"):
        out = cv2.GaussianBlur(base, (0, 0), 0.8)
        r, amp = (ir * 1.12, 14) if kind == "clear" else (ir * 0.78, 45)
        out = out + amp * np.exp(-((d - r) / 1.5) ** 2)
        return np.clip(out, 0, 255).astype(np.uint8)

    alpha = ALPHA[kind]
    inner, outer = pr * 1.05, ir * 1.0          # zjenica ostaje prozirna
    theta = (np.arctan2(yy - cy, xx - cx) + rot) % (2 * np.pi)
    rho = np.clip((d - inner) / (outer - inner), 0, 1)
    pat = cv2.remap(PATTERN.astype(np.float32),
                    (theta / (2 * np.pi) * (PW - 1)).astype(np.float32),
                    (rho * (PH - 1)).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ring = np.clip(np.minimum(d - inner, outer - d) / 3.0, 0, 1)   # mekani rubovi
    out = base * (1 - alpha * ring) + pat * alpha * ring
    out -= 35 * np.exp(-((d - outer) / 1.5) ** 2)                  # tamni vanjski obris leće
    return np.clip(out, 0, 255).astype(np.uint8)


def lens_truth(img, lensed):
    """Točna maska leće: pikseli koji su se promijenili za više od 20 razina (kao kod odsjaja)."""
    return np.abs(lensed.astype(int) - img.astype(int)) > 20


def make_transform(kind):
    """Funkcija za encode_all: transform(img, path) -> slika s lećom."""
    return lambda img, path: add_lens(img, path, kind)