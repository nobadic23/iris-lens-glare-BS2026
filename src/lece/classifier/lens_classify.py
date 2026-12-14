
import sys
# --- putanje ---
from pathlib import Path as _P
_src = _P(__file__).resolve()
while _src.name != "src":
    _src = _src.parent
_dirs = [_src, _src / "odsjaj"] + [d for d in (_src / "lece").iterdir()
                                   if d.is_dir() and d.name != "__pycache__"]
for _d in _dirs:
    if _d.exists():
        sys.path.insert(0, str(_d))
# --- kraj putanja ---

from pathlib import Path


import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from encode import SPLIT_CSV
from lens_features import CLASSES, load_features


def get_xy(df, split, feats):
    X, y, paths = [], [], []
    for p in df[df["split"] == split]["path"]:
        for k in CLASSES:
            if (p, k) in feats:
                X.append(feats[(p, k)])
                y.append(k)
                paths.append(p)
    return np.array(X), np.array(y), paths


if __name__ == "__main__":
    df = pd.read_csv(SPLIT_CSV)
    feats = load_features()
    Xtr, ytr, _ = get_xy(df, "train", feats)
    Xva, yva, _ = get_xy(df, "val", feats)
    Xte, yte, pte = get_xy(df, "test", feats)

    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    }
    best, best_f1 = None, -1
    for name, m in models.items():
        m.fit(Xtr, ytr)
        f1 = f1_score(yva, m.predict(Xva), average="macro")
        print(f"{name}: val macro F1 = {f1:.3f}")
        if f1 > best_f1:
            best, best_name, best_f1 = m, name, f1
    print(f"\nOdabran model (na val): {best_name}")

    pred = best.predict(Xte)
    print(f"Test točnost: {accuracy_score(yte, pred):.3f}, macro F1: {f1_score(yte, pred, average='macro'):.3f}")
    cm = pd.DataFrame(confusion_matrix(yte, pred, labels=CLASSES),
                      index=[f"prava_{c}" for c in CLASSES],
                      columns=[f"pred_{c}" for c in CLASSES])
    pd.set_option("display.width", 200)
    print("\nMatrica zabune (test):")
    print(cm.to_string())
    print("\nOdziv po klasi:")
    print((cm.values.diagonal() / cm.values.sum(axis=1)).round(3), CLASSES)

    pd.DataFrame({"path": pte, "kind": yte, "pred": pred}).to_csv("results/lens_cls_pred.csv", index=False)
    cm.to_csv("results/lens_confusion.csv")
    print("\nSpremljeno: results/lens_cls_pred.csv, results/lens_confusion.csv")

    # spremi model i LBP referencu za demo.py (results/models/ ide na GitHub)
    import shutil
    import joblib
    from lens_lbp import REF_PKL
    models = Path("results/models")
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, models / "lens_classifier.joblib", compress=3)
    shutil.copy(REF_PKL, models / "lbp_ref.pkl")
    print(f"Spremljeno: {models / 'lens_classifier.joblib'} i {models / 'lbp_ref.pkl'}")
