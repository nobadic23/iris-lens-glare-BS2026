import csv, random
from pathlib import Path

ROOT = Path("data/CASIA-Iris-Interval")
SEED = 42

rows = []
for img in sorted(ROOT.rglob("*.jpg")):
    eye = img.parent.name          # L ili R
    subject = img.parent.parent.name   # 001, 002...
    rows.append({"path": img.as_posix(), "subject": subject, "eye": eye,
                 "identity": f"{subject}_{eye}"})

subjects = sorted({r["subject"] for r in rows})
random.Random(SEED).shuffle(subjects)
n = len(subjects)
split_of = {}
for i, s in enumerate(subjects):
    split_of[s] = "train" if i < 0.6 * n else "val" if i < 0.8 * n else "test"
for r in rows:
    r["split"] = split_of[r["subject"]]

with open("data/split.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader(); w.writerows(rows)

for s in ("train", "val", "test"):
    sub = [r for r in rows if r["split"] == s]
    print(s, len({r["subject"] for r in sub}), "ispitanika,", len(sub), "slika")