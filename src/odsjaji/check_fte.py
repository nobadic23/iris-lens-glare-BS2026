import pickle
from pathlib import Path

CACHE_DIR = Path("results/cache")


def failed(variant):
    """Vrati skup slika koje se nisu uspjele kodirati."""
    with open(CACHE_DIR / f"templates_{variant}.pkl", "rb") as f:
        templates = pickle.load(f)
    return {p for p, t in templates.items() if t is None}


f10 = failed("A_glare10")
f20 = failed("A_glare20")
f30 = failed("A_glare30")

print("Neuspjele slike: r10 =", len(f10), " r20 =", len(f20), " r30 =", len(f30))
print("Propale i kod r10 i kod r20:", len(f10 & f20))
print("Propale samo kod r10:", len(f10 - f20))
print("Propale samo kod r20:", len(f20 - f10))
print("Propale kod r10, a kod r30 prošle:", len(f10 - f30))