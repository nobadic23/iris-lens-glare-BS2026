# Utjecaj kontaktnih leća i odsjaja na uspješnost prepoznavanja šarenice

Projekt iz kolegija **Biometrijski sustavi** (FOI Varaždin, 2026./2027.)
Autorice: **Ema Mučić** i **Nina Obadić**

Repozitorij sadrži programski kod, podjelu podataka i rezultate eksperimenata kojima se ispituje kako
sintetički zrcalni odsjaji i sintetičke kontaktne leće utječu na prepoznavanje šarenice te pomaže li
otkrivanje, popunjavanje, maskiranje ili odbijanje degradiranih snimaka. Prepoznavanje se provodi
bibliotekom [open-iris](https://github.com/worldcoin/open-iris) (Worldcoin AI) na podskupu
CASIA-Iris-Interval baze CASIA-IrisV4.

---

## Struktura repozitorija

```
iris-lens-glare-BS2026/
├── data/
│   └── split.csv            podjela slika na train / val / test (po ispitanicima, sjeme 42)
├── src/
│   ├── make_split.py        izrada podjele podataka
│   ├── encode.py            izrada iris kodova (zajedničko)
│   ├── evaluate.py          usporedba kodova i metrike (zajedničko)
│   ├── odsjaji/             sintetički odsjaji, varijante A, B, M, BM i D
│   └── lece/                sintetičke kontaktne leće, varijante A, C i D
│       ├── generator/       geometrija oka i generiranje leća
│       ├── detector/        LBP detektor zahvaćenih područja
│       ├── classifier/      klasifikacija vrste leće
│       ├── variants/        varijante sustava
│       ├── analysis/        objedinjavanje i analiza rezultata
│       └── figures/         grafički prikazi
├── demo.py                  kratka demonstracija na jednom paru slika
├── run_all.py               pokretanje svih eksperimenata redom
├── results/                 rezultati (CSV) i grafovi (results/figures)
│   └── cache/               međurezultati (iris kodovi, udaljenosti) – nije na GitHubu
└── requirements.txt
```

---

## 1. Priprema okruženja

Potreban je **Python 3.10** (open-iris 1.11.2 ne radi s novijim inačicama).

Windows (PowerShell), iz korijena repozitorija:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

ili, uz alat [uv](https://docs.astral.sh/uv/):

```powershell
uv venv --python 3.10
.venv\Scripts\activate
uv pip install -r requirements.txt
```

Pri prvom pokretanju open-iris s platforme Hugging Face automatski preuzima unaprijed naučenu
segmentacijsku mrežu (`Worldcoin/iris-semantic-segmentation`), pa je za taj korak potrebna internetska veza.

---

## 2. Podaci

Baza **nije** dio repozitorija. Podskup **CASIA-Iris-Interval** (2639 slika, 249 ispitanika) treba
preuzeti zasebno:

- službena stranica: https://nlpr-sir.github.io/dataset/casia-irisv4
- korištena kopija (službene poveznice u vrijeme izrade nisu radile):
  https://huggingface.co/datasets/chitradrishti/CASIA-IRIS

Slike treba raspakirati tako da struktura bude:

```
data/CASIA-Iris-Interval/001/L/S1001L01.jpg
data/CASIA-Iris-Interval/001/R/...
...
data/CASIA-Iris-Interval/249/...
```

Datoteka `data/split.csv` već je u repozitoriju. Ako se želi ponovno izraditi, `python src/make_split.py`
daje istu podjelu (sjeme 42).

**Uvjeti korištenja baze:** CASIA-IrisV4 smije se koristiti samo za istraživanje i obrazovanje, ne smije
se dalje distribuirati, a radovi koji je koriste moraju je citirati. Zato slike baze nisu objavljene u
ovom repozitoriju.

---

## 3. Demonstracija

Kratka demonstracija na jednom paru slika istog oka (traje oko pola minute):

```powershell
python demo.py
python demo.py --odsjaj 20 --leca cos3     # druga veličina odsjaja i druga leća
```

Skripta upisanu sliku uspoređuje s novom snimkom istog oka, i to:

1. bez degradacija (osnovni sustav),
2. s odsjajem: varijanta A (segmentacijska mreža odsjaj označi kao zjenicu, kodiranje ne uspije) i
   varijanta BM (odsjaj se pronađe top-hat transformacijom, popuni i izuzme iz usporedbe),
3. s kozmetičkom lećom: varijante A, C (maskiranje područja koja pronađe LBP detektor) i
   D (klasifikator prepozna leću i snimka se odbije).

Rezultati se ispisuju u terminalu, a slika sa svim koracima sprema se u `results/demo.png`.
Za dio s lećama koriste se naučeni klasifikator i LBP referenca iz `results/models/`, koje sprema
`lens_classify.py`.

## 4. Pokretanje eksperimenata

Sve naredbe pokreću se **iz korijena repozitorija**, uz aktivirano okruženje. Međurezultati se spremaju u
`results/cache/`, pa se pojedini koraci mogu ponavljati bez ponovnog pokretanja prethodnih.
Kodiranje jednog skupa od 478 testnih slika traje nekoliko minuta.

### Sve odjednom

```powershell
python run_all.py              # svi eksperimenti redom
python run_all.py odsjaji      # osnovni sustav i odsjaji
python run_all.py lece         # osnovni sustav i kontaktne leće
python run_all.py --popis      # samo ispiše korake
```

Skripta pokreće korake navedene u nastavku istim redoslijedom i zaustavlja se ako neki korak ne uspije.

### Pojedinačni koraci

### 3.1. Osnovni sustav (bez degradacija)

```powershell
python src/encode.py            # kodovi testnog skupa  -> results/cache/templates_A.pkl
python src/evaluate.py A        # FTE, EER, FNMR, prosječne udaljenosti
```

### 3.2. Odsjaji (`src/odsjaji`)

| Korak | Naredba | Rezultat |
|---|---|---|
| pregled sintetičkog odsjaja | `python src/odsjaji/glare.py` | `results/glare_preview.png` |
| metoda 1: globalni prag (val skup) | `python src/odsjaji/tune_glare_prag.py` | `results/glare_tuning_val_prag.csv` |
| metoda 2: top-hat, odabir parametara (val skup) | `python src/odsjaji/tune_glare.py` | `results/glare_tuning_val_tophat.csv` |
| varijanta A s odsjajem (veličina i broj mrlja) | `python src/odsjaji/run_glare.py` | `templates_A_glare*.pkl` |
| varijanta B (popunjavanje) | `python src/odsjaji/run_variant_b.py` | `templates_B*.pkl` |
| varijanta M (maskiranje) | `python src/odsjaji/run_variant_m.py M` | `templates_M*.pkl` |
| varijanta BM (popunjavanje + maskiranje) | `python src/odsjaji/run_variant_m.py BM` | `templates_BM*.pkl` |
| udio šarenice prekriven odsjajem | `python src/odsjaji/coverage_d.py` | `results/glare_coverage.csv` |
| varijanta D (odbijanje) | `python src/odsjaji/evaluate_d.py` | `results/variant_d.csv` |
| grafovi i zbirne tablice | `python src/odsjaji/make_plots.py` | `results/figures/` |

Metrike pojedine varijante mogu se ispisati s `python src/evaluate.py <naziv>`, npr.
`python src/evaluate.py BM_glare20`.

Analiza neuspjelog kodiranja (potpoglavlje 6.3 dokumentacije):

```powershell
python src/odsjaji/check_fte.py     # usporedba popisa neuspjelih slika pri 10, 20 i 30 px
python src/odsjaji/inspect_fte.py   # primjeri slika koje ne prolaze pri 15 px, a prolaze pri 20 px
python src/odsjaji/show_masks.py    # maske segmentacije za te primjere
```

### 3.3. Kontaktne leće (`src/lece`)

| Korak | Naredba |
|---|---|
| geometrija zjenice i šarenice | `python src/lece/generator/lens_geometry.py all` |
| pregled sintetičkih leća | `python src/lece/generator/lens_preview.py` |
| referentni LBP histogrami (train) | `python src/lece/detector/lens_fit.py` |
| prag detekcije (val) | `python src/lece/detector/lens_tune.py` |
| značajke za klasifikaciju | `python src/lece/classifier/lens_features.py` |
| učenje i odabir klasifikatora (sprema model u `results/models/`) | `python src/lece/classifier/lens_classify.py` |
| varijanta A s lećama | `python src/lece/variants/run_variant_a_lens.py` |
| varijanta C (maskiranje) | `python src/lece/variants/run_variant_c.py` |
| objedinjeni rezultati A i C | `python src/lece/analysis/lens_summary.py` |
| varijanta D (odbijanje) | `python src/lece/variants/lens_variant_d.py` |
| uzroci neuspjelog kodiranja u C | `python src/lece/analysis/lens_fte_reasons.py` |
| grafovi | `python src/lece/figures/fig_*.py` |

---

## 5. Rezultati

Gotovi rezultati nalaze se u mapi `results/`:

- `results/figures/` – grafovi korišteni u dokumentaciji
- `results/figures/rezultati_varijante.csv` – FTE, EER, FNMR i udio prepoznatih parova za varijante A, M, B i BM
- `results/variant_d.csv` – varijanta D za odsjaje
- `results/lens_summary.csv`, `results/variant_d_lens.csv` – rezultati za kontaktne leće
- `results/lens_confusion.csv`, `results/lens_cls_pred.csv` – klasifikacija leća
- `results/models/` – naučeni klasifikator leća i LBP referenca (koristi ih `demo.py`)

---

## 6. Doprinos članica tima

- **Nina Obadić** – sintetički odsjaji, otkrivanje i uklanjanje odsjaja, varijante A, B, M, BM i D za odsjaje,
  zajedničke skripte za podjelu podataka, kodiranje i evaluaciju
- **Ema Mučić** – sintetičke kontaktne leće, LBP detektor, klasifikacija leća, varijante A, C i D za leće
