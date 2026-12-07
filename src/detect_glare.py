import cv2
import numpy as np

MAX_AREA = 10000  # odsjaj je mrlja, a ne cijelo područje slike
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))  # veće od najveće mrlje
LASHES = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))      # uklanja tanke trepavice


def glare_strength(img):
    """
    Za svaki piksel: koliko je svjetliji od svoje okoline (bijeli top-hat).
    Koža je svijetla, ali i njena okolina, pa dobije malu vrijednost.
    Odsjaj je svijetao usred tamne šarenice, pa dobije veliku vrijednost.
    """
    no_lashes = cv2.morphologyEx(img, cv2.MORPH_CLOSE, LASHES)
    return cv2.morphologyEx(no_lashes, cv2.MORPH_TOPHAT, KERNEL)


def mask_from_strength(strength, threshold=40, grow=2):
    """Od jačine odsjaja napravi masku (1 = odsjaj)."""
    bright = (strength >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    keep = stats[:, cv2.CC_STAT_AREA] <= MAX_AREA
    keep[0] = False  # 0 je pozadina
    mask = keep[labels].astype(np.uint8)

    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, k)
    return mask


def detect_glare(img, threshold=40, grow=2):
    """Pronađe odsjaj na sivoj slici oka i vrati masku (1 = odsjaj)."""
    return mask_from_strength(glare_strength(img), threshold, grow)


def remove_glare(img, threshold=40, grow=2):
    """Pronađe odsjaj i zakrpa ga bojom okolnih piksela (inpainting)."""
    mask = detect_glare(img, threshold, grow)
    if not mask.any():
        return img
    return cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)