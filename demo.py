"""
Demonstracija sustava na jednom paru slika istog oka (traje oko pola minute).

Pokretanje iz korijena repozitorija, uz aktivirano okruženje:
    python demo.py
    python demo.py --odsjaj 20 --leca cos3
    python demo.py --upis data/CASIA-Iris-Interval/007/R/S1007R01.jpg --slika data/CASIA-Iris-Interval/007/R/S1007R05.jpg

Što se prikazuje:
  1. osnovni sustav: nova snimka uspoređuje se s upisanom (ista osoba)
  2. odsjaj:  A (bez popravka) i BM (popunjavanje + maskiranje)
  3. leća:    A (bez popravka), C (maskiranje LBP detektorom) i D (odbijanje klasifikatorom)

Rezultat se ispisuje u terminalu i sprema u results/demo.png.
Za dio s lećama potrebni su results/models/lbp_ref.pkl i results/models/lens_classifier.joblib
(nastaju skriptama lens_fit.py i lens_classify.py). Ako ih nema, taj se dio preskače.
"""
import argparse
import os
import pickle
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # skripte koriste putanje relativne na korijen repozitorija
for d in ["src", "src/odsjaji", "src/lece/detector", "src/lece/classifier", "src/lece/generator"]:
    sys.path.insert(0, str(ROOT / d))
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import iris

import glare_mask
from encode import EYE_SIDE
from glare import add_glare
from detect_glare import detect_glare
from run_variant_b import THRESHOLD as GLARE_T, GROW as GLARE_G

# EER prag osnovnog sustava na čistim testnim slikama (potpoglavlje 5.2)
PRAG = 0.3277
MODELS = ROOT / "results" / "models"
OUT = ROOT / "results" / "demo.png"

UPIS = "data/CASIA-Iris-Interval/002/L/S1002L01.jpg"
SLIKA = "data/CASIA-Iris-Interval/002/L/S1002L04.jpg"


# ----------------------------------------------------------------- pomoćno
def kodiraj(pipeline, img, path):
    """Vrati (iris kod ili None, naziv greške ili None)."""
    eye = Path(path).parent.name
    out = pipeline.estimate(iris.IRImage(img_data=img, image_id=path, eye_side=EYE_SIDE[eye]))
    if out["error"]:
        return None, out["error"].get("error_type", "greška")
    return out["iris_template"], None


def maska_segmentacije(pipeline):
    """Maske koje je napravila segmentacijska mreža u zadnjem pokretanju."""
    r = pipeline.call_trace.get("segmentation_binarization")
    return None if r is None else r[0]


def odluka(hd):
    return "ISTA OSOBA" if hd <= PRAG else "RAZLICITE OSOBE"


def ispisi(oznaka, hd, greska):
    if greska:
        print(f"   {oznaka:34} kodiranje nije uspjelo ({greska})  ->  FTE, korisnik nije prepoznat")
        return f"FTE: {greska}"
    tekst = "ista osoba ✓" if hd <= PRAG else "različite osobe ✗"
    print(f"   {oznaka:34} HD = {hd:.3f}  ->  {tekst}")
    return f"HD {hd:.3f}: {odluka(hd)}"


def ploca(img, naslov, opis="", boja=(40, 40, 40), maske=None):
    """Jedna sličica 320 x 280 s naslovom iznad i opisom ispod."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR).astype(np.float32)
    for m, c in (maske or []):
        m = m.astype(bool)
        out[m] = 0.45 * out[m] + 0.55 * np.array(c)
    out = cv2.resize(out.astype(np.uint8), (320, 280))
    gore = np.full((30, 320, 3), 255, np.uint8)
    dolje = np.full((30, 320, 3), 255, np.uint8)
    cv2.putText(gore, naslov, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(dolje, opis, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, boja, 1, cv2.LINE_AA)
    return cv2.vconcat([gore, out, dolje])


def boja_za(hd):
    """Zeleno ako je prepoznat, crveno ako nije (ili kodiranje nije uspjelo)."""
    return (0, 140, 0) if hd is not None and hd <= PRAG else (0, 0, 200)


def seg_boje(m):
    """Zjenica crveno, šarenica zeleno."""
    return [] if m is None else [(m.iris_mask, (0, 200, 0)), (m.pupil_mask, (0, 0, 255))]


def redak(ploce, n=5):
    prazno = np.full_like(ploce[0], 255)
    return cv2.hconcat(ploce + [prazno] * (n - len(ploce)))


def naslov_retka(tekst, sirina):
    r = np.full((36, sirina, 3), 235, np.uint8)
    cv2.putText(r, tekst, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return r


# ----------------------------------------------------------------- demo
def main():
    ap = argparse.ArgumentParser(description="Demonstracija: odsjaji i kontaktne leće")
    ap.add_argument("--upis", default=UPIS, help="upisana (referentna) slika")
    ap.add_argument("--slika", default=SLIKA, help="nova snimka istog oka")
    ap.add_argument("--odsjaj", type=int, default=15, help="polumjer odsjaja u px (10-30)")
    ap.add_argument("--leca", default="cos2", choices=["clear", "rim", "cos1", "cos2", "cos3"])
    ap.add_argument("--ne-otvaraj", action="store_true", help="ne otvaraj sliku na kraju")
    ap.add_argument("--modeli", default=str(MODELS), help="mapa s lbp_ref.pkl i lens_classifier.joblib")
    a = ap.parse_args()

    for p in (a.upis, a.slika):
        if not Path(p).exists():
            sys.exit(f"Nema slike {p}. Upute za preuzimanje baze su u README.md.")
    if Path(a.upis).parent != Path(a.slika).parent:
        print("Napomena: upisana i nova slika nisu istog oka, pa je očekivana odluka 'različite osobe'.")

    print("Učitavam open-iris...")
    std = iris.IRISPipeline()
    bm = glare_mask.make_pipeline()          # open-iris s vlastitom maskom šuma
    matcher = iris.HammingDistanceMatcher()

    upis = cv2.imread(a.upis, cv2.IMREAD_GRAYSCALE)
    slika = cv2.imread(a.slika, cv2.IMREAD_GRAYSCALE)
    t_upis, _ = kodiraj(std, upis, a.upis)
    if t_upis is None:
        sys.exit("Upisanu sliku nije moguće kodirati, odaberi drugu (--upis).")

    # 1. osnovni sustav
    print(f"\nUpisana slika: {a.upis}\nNova snimka:   {a.slika}\nPrag odluke:   HD <= {PRAG}")
    print("\n1) OSNOVNI SUSTAV (bez degradacija)")
    t, g = kodiraj(std, slika, a.slika)
    hd0 = matcher.run(t_upis, t) if t else None
    opis0 = ispisi("nova snimka", hd0, g)
    red1 = [ploca(upis, "Upisana slika"),
            ploca(slika, "Nova snimka", opis0, boja_za(hd0))]

    # 2. odsjaj
    print(f"\n2) ODSJAJ (dvije mrlje, polumjer {a.odsjaj} px)")
    s_odsjaj = add_glare(slika, a.slika, radius=a.odsjaj)
    t, g = kodiraj(std, s_odsjaj, a.slika)
    seg_a = maska_segmentacije(std)
    hd_a = matcher.run(t_upis, t) if t else None
    opis_a = ispisi("A  (bez popravka)", hd_a, g)
    if g == "VectorizationError" and seg_a is not None:
        print("      segmentacijska mreža označila je mrlju kao zjenicu (crveno na slici)")

    m_odsjaj = detect_glare(s_odsjaj, GLARE_T, GLARE_G)
    glare_mask.CURRENT_MASK = m_odsjaj.astype(bool)       # izuzima se iz usporedbe
    popravljena = cv2.inpaint(s_odsjaj, m_odsjaj, 5, cv2.INPAINT_TELEA) if m_odsjaj.any() else s_odsjaj
    t, g = kodiraj(bm, popravljena, a.slika)
    glare_mask.CURRENT_MASK = None
    seg_bm = maska_segmentacije(bm)
    hd_bm = matcher.run(t_upis, t) if t else None
    opis_bm = ispisi("BM (popunjavanje + maskiranje)", hd_bm, g)

    red2 = [ploca(s_odsjaj, f"Odsjaj {a.odsjaj} px"),
            ploca(s_odsjaj, "A: segmentacija", opis_a, boja_za(hd_a),
                  seg_boje(seg_a)),
            ploca(s_odsjaj, "Top-hat: pronadjen odsjaj", "", maske=[(m_odsjaj, (0, 200, 255))]),
            ploca(popravljena, "BM: popunjeno, segmentacija", opis_bm,
                  boja_za(hd_bm), seg_boje(seg_bm))]

    # 3. kontaktna leća
    red3 = None
    ref_pkl, clf_file = Path(a.modeli) / "lbp_ref.pkl", Path(a.modeli) / "lens_classifier.joblib"
    print(f"\n3) KONTAKTNA LEĆA ({a.leca})")
    if not (ref_pkl.exists() and clf_file.exists()):
        print(f"   preskačem: nema {ref_pkl.name} ili {clf_file.name} u results/models/")
    else:
        import joblib
        from lens_geometry import estimate_geometry
        from lece.generator.lens_gen import add_lens
        from lens import detect_lens_regions
        from lens_features import features

        with open(ref_pkl, "rb") as f:
            ref = pickle.load(f)
        clf = joblib.load(clf_file)

        geom = estimate_geometry(std, slika, a.slika)
        s_leca = add_lens(slika, a.slika, a.leca, geom)

        t, g = kodiraj(std, s_leca, a.slika)
        hd_la = matcher.run(t_upis, t) if t else None
        opis_la = ispisi("A  (bez popravka)", hd_la, g)

        m_leca = detect_lens_regions(s_leca, geom, ref)
        glare_mask.CURRENT_MASK = m_leca.astype(bool)
        t, g = kodiraj(bm, s_leca, a.slika)
        glare_mask.CURRENT_MASK = None
        hd_lc = matcher.run(t_upis, t) if t else None
        opis_lc = ispisi("C  (maskiranje LBP detektorom)", hd_lc, g)

        pred_cisto = clf.predict([features(slika, geom, ref)])[0]
        pred_leca = clf.predict([features(s_leca, geom, ref)])[0]
        odbij = pred_leca != "none"
        print(f"   {'D  (klasifikator)':34} bez leće: '{pred_cisto}' -> "
              f"{'prihvaćeno' if pred_cisto == 'none' else 'odbijeno'};  "
              f"s lećom: '{pred_leca}' -> {'snimka ODBIJENA' if odbij else 'prihvaćeno'}")

        red3 = [ploca(s_leca, f"Leca {a.leca}"),
                ploca(s_leca, "A: bez popravka", opis_la, boja_za(hd_la)),
                ploca(s_leca, "C: LBP detektor (crveno)", opis_lc,
                      boja_za(hd_lc), [(m_leca, (0, 0, 255))]),
                ploca(s_leca, f"D: klasifikator -> {pred_leca}",
                      "snimka ODBIJENA" if odbij else "snimka prihvacena",
                      (0, 0, 200) if odbij else (0, 140, 0))]

    # slika s rezultatima
    retci = [redak(red1), redak(red2)] + ([redak(red3)] if red3 else [])
    w = retci[0].shape[1]
    dijelovi = [naslov_retka("1. Osnovni sustav", w), retci[0],
                naslov_retka(f"2. Odsjaj {a.odsjaj} px: A (bez popravka) i BM (popunjavanje + maskiranje)", w), retci[1]]
    if red3:
        dijelovi += [naslov_retka(f"3. Kontaktna leca {a.leca}: A, C (maskiranje) i D (odbijanje)", w), retci[2]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT), cv2.vconcat(dijelovi))
    print(f"\nSlika spremljena: {OUT.relative_to(ROOT)}")
    if sys.platform == "win32" and not a.ne_otvaraj:
        os.startfile(OUT)


if __name__ == "__main__":
    main()
