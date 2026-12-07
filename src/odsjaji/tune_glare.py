import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

import cv2
import numpy as np
import pandas as pd

from encode import SPLIT_CSV
from glare import add_glare
from detect_glare import glare_strength, mask_from_strength

RADII = [10, 20, 30]
THRESHOLDS = [80, 100, 120, 140]  # koliko piksel mora biti svjetliji od okoline
GROWS = [0, 2, 4]

if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    val = df[df["split"] == "val"]
    images = [(p, cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in val["path"]]
    print(f"Val skup: {len(images)} slika")

    rows = []
    for r in RADII:
        print(f"Radius {r}...")
        data = []
        for p, img in images:
            g = add_glare(img, p, radius=r)
            truth = np.abs(g.astype(int) - img.astype(int)) > 20  # gdje smo nacrtale mrlju
            data.append((glare_strength(g), truth))  # top-hat se računa samo jednom

        for t in THRESHOLDS:
            for k in GROWS:
                tp = fp = fn = 0
                for strength, truth in data:
                    found = mask_from_strength(strength, t, k).astype(bool)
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
    res.to_csv("results/glare_tuning_val_tophat.csv", index=False)

    summary = (res.groupby(["threshold", "grow"])[["recall", "precision", "iou"]]
                  .mean().sort_values("iou", ascending=False))
    print("\nProsjek preko svih veličina mrlje (najbolje gore):")
    print(summary.round(3).to_string())
    t, k = summary.index[0]
    print(f"\nNajbolje: threshold={t}, grow={k}")