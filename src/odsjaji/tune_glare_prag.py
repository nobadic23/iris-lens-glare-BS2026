"""
Metoda 1 (potpoglavlje 5.4): otkrivanje odsjaja globalnim pragom svjetline.
Na validacijskom skupu ispituje kombinacije praga T i proširenja g i sprema
odziv, preciznost i IoU u results/glare_tuning_val_prag.csv.
Usporedba s metodom 2 (top-hat) nalazi se u tune_glare.py.

Pokretanje iz korijena repozitorija:
    python src/odsjaji/tune_glare_prag.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

import cv2
import numpy as np
import pandas as pd

from encode import SPLIT_CSV
from glare import add_glare

RADII = [10, 20, 30]
THRESHOLDS = [180, 200, 220, 240]  # apsolutna svjetlina piksela
GROWS = [0, 2, 4, 6]
MAX_AREA = 5000  # veća svijetla područja su koža, a ne odsjaj


def mask_global(img, threshold, grow):
    """Odsjaj = pikseli svjetline barem jednake pragu, samo mala povezana područja, proširena za grow piksela."""
    bright = (img >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    keep = stats[:, cv2.CC_STAT_AREA] <= MAX_AREA
    keep[0] = False  # 0 je pozadina
    mask = keep[labels].astype(np.uint8)
    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, k)
    return mask


def tune(images, out_csv):
    rows = []
    for r in RADII:
        print(f"Radius {r}...")
        data = []
        for p, img in images:
            g = add_glare(img, p, radius=r)
            truth = np.abs(g.astype(int) - img.astype(int)) > 20  # gdje smo nacrtale mrlju
            data.append((g, truth))

        for t in THRESHOLDS:
            for k in GROWS:
                tp = fp = fn = 0
                for g, truth in data:
                    found = mask_global(g, t, k).astype(bool)
                    tp += np.sum(found & truth)    # pronađen pravi odsjaj
                    fp += np.sum(found & ~truth)   # krivo proglašen odsjajem
                    fn += np.sum(~found & truth)   # odsjaj koji je promakao
                rows.append({
                    "radius": r, "threshold": t, "grow": k,
                    "recall": tp / (tp + fn),
                    "precision": tp / (tp + fp),
                    "iou": tp / (tp + fp + fn),
                })
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    return res


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    val = df[df["split"] == "val"]
    images = [(p, cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in val["path"]]
    print(f"Val skup: {len(images)} slika")

    res = tune(images, "results/glare_tuning_val_prag.csv")

    summary = (res.groupby(["threshold", "grow"])[["recall", "precision", "iou"]]
                  .mean().sort_values("iou", ascending=False))
    print("\nProsjek preko svih veličina mrlje (najbolje gore):")
    print(summary.round(3).to_string())
