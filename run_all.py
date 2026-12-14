"""
Pokreće sve eksperimente redom, od podjele podataka do grafova.

Pokretanje iz korijena repozitorija (uz aktivirano okruženje):
    python run_all.py              # sve
    python run_all.py odsjaji      # samo osnovni sustav i odsjaji
    python run_all.py lece         # samo osnovni sustav i kontaktne leće
    python run_all.py --popis      # samo ispiše korake, ništa ne pokreće

Ako neki korak javi grešku, izvođenje se zaustavlja. Međurezultati ostaju u
results/cache/, pa se nakon popravka pojedini koraci mogu pokrenuti i ručno.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ZAJEDNICKO = [
    ("Podjela podataka (train/val/test)", ["src/make_split.py"]),
    ("Osnovni sustav: kodiranje testnog skupa", ["src/encode.py"]),
    ("Osnovni sustav: metrike", ["src/evaluate.py", "A"]),
]

ODSJAJI = [
    ("Pregled sintetičkog odsjaja", ["src/odsjaji/glare.py"]),
    ("Metoda 1 (globalni prag) na val skupu", ["src/odsjaji/tune_glare_prag.py"]),
    ("Metoda 2 (top-hat) na val skupu", ["src/odsjaji/tune_glare.py"]),
    ("Varijanta A s odsjajem (veličina i broj mrlja)", ["src/odsjaji/run_glare.py"]),
    ("Varijanta B (popunjavanje)", ["src/odsjaji/run_variant_b.py"]),
    ("Varijanta M (maskiranje)", ["src/odsjaji/run_variant_m.py", "M"]),
    ("Varijanta BM (popunjavanje i maskiranje)", ["src/odsjaji/run_variant_m.py", "BM"]),
    ("Prekrivenost šarenice odsjajem", ["src/odsjaji/coverage_d.py"]),
    ("Varijanta D (odbijanje)", ["src/odsjaji/evaluate_d.py"]),
    ("Analiza neuspjelog kodiranja", ["src/odsjaji/check_fte.py"]),
    ("Primjeri neuspjelog kodiranja", ["src/odsjaji/inspect_fte.py"]),
    ("Maske segmentacije za primjere", ["src/odsjaji/show_masks.py"]),
    ("Grafovi i zbirne tablice (odsjaji)", ["src/odsjaji/make_plots.py"]),
]

LECE = [
    ("Geometrija zjenice i šarenice", ["src/lece/generator/lens_geometry.py", "all"]),
    ("Pregled sintetičkih leća", ["src/lece/generator/lens_preview.py"]),
    ("Referentni LBP histogrami (train)", ["src/lece/detector/lens_fit.py"]),
    ("Prag detekcije (val)", ["src/lece/detector/lens_tune.py"]),
    ("Značajke za klasifikaciju", ["src/lece/classifier/lens_features.py"]),
    ("Učenje i odabir klasifikatora", ["src/lece/classifier/lens_classify.py"]),
    ("Varijanta A s lećama", ["src/lece/variants/run_variant_a_lens.py"]),
    ("Varijanta C (maskiranje)", ["src/lece/variants/run_variant_c.py"]),
    ("Objedinjeni rezultati A i C", ["src/lece/analysis/lens_summary.py"]),
    ("Varijanta D (odbijanje)", ["src/lece/variants/lens_variant_d.py"]),
    ("Uzroci neuspjelog kodiranja u C", ["src/lece/analysis/lens_fte_reasons.py"]),
    ("Graf: geometrija", ["src/lece/figures/fig_geometry.py"]),
    ("Graf: primjeri detekcije", ["src/lece/figures/fig_examples.py"]),
    ("Graf: matrica zabune", ["src/lece/figures/fig_confusion.py"]),
    ("Graf: razdiobe udaljenosti", ["src/lece/figures/fig_hd.py"]),
    ("Graf: usporedba varijanti", ["src/lece/figures/fig_variants.py"]),
]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dio = args[0] if args else "sve"
    if dio not in ("sve", "odsjaji", "lece"):
        sys.exit("Upotreba: python run_all.py [sve|odsjaji|lece] [--popis]")

    koraci = list(ZAJEDNICKO)
    if dio in ("sve", "odsjaji"):
        koraci += ODSJAJI
    if dio in ("sve", "lece"):
        koraci += LECE

    if "--popis" in sys.argv:
        for i, (naziv, cmd) in enumerate(koraci, 1):
            print(f"{i:2}. {naziv:50} python {' '.join(cmd)}")
        return

    if not (ROOT / "data" / "CASIA-Iris-Interval").exists():
        sys.exit("Nema mape data/CASIA-Iris-Interval. Upute za preuzimanje baze su u README.md.")

    pocetak = time.time()
    for i, (naziv, cmd) in enumerate(koraci, 1):
        print(f"\n{'=' * 70}\n[{i}/{len(koraci)}] {naziv}\n    python {' '.join(cmd)}\n{'=' * 70}", flush=True)
        t = time.time()
        rez = subprocess.run([sys.executable, *cmd], cwd=ROOT)
        if rez.returncode != 0:
            sys.exit(f"\nKorak '{naziv}' nije uspio (kod {rez.returncode}). Izvođenje je zaustavljeno.")
        print(f"--> gotovo za {time.time() - t:.0f} s")

    print(f"\nSvi koraci završeni za {(time.time() - pocetak) / 60:.1f} min. Rezultati su u mapi results/.")


if __name__ == "__main__":
    main()
