"""
Spremi maske koje open-iris napravi za jednu sliku, kao crno-bijele PNG slike
(bijelo = 1 / True, crno = 0 / False).

Pokretanje iz korijena repozitorija:
    python src/odsjaji/save_masks.py data/CASIA-Iris-Interval/001/L/S1001L01.jpg L
    python src/odsjaji/save_masks.py data/CASIA-Iris-Interval/001/L/S1001L01.jpg L --glare 15

Rezultat: results/masks/<ime_slike>/*.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # zajedničke skripte iz src/

import cv2
import numpy as np
import iris

from encode import EYE_SIDE
from glare import add_glare


def to_png(mask):
    """Binarnu masku (True/False) pretvori u sliku: True -> bijelo, False -> crno."""
    return (np.asarray(mask).astype(bool) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="putanja do slike")
    ap.add_argument("eye", choices=["L", "R"], help="lijevo ili desno oko")
    ap.add_argument("--glare", type=int, default=0, help="polumjer sintetičkog odsjaja (0 = bez)")
    args = ap.parse_args()

    img = cv2.imread(args.path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Ne mogu učitati {args.path}")
    if args.glare:
        img = add_glare(img, args.path, radius=args.glare)

    out_dir = Path("results/masks") / (Path(args.path).stem + (f"_glare{args.glare}" if args.glare else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "0_slika.png"), img)

    pipeline = iris.IRISPipeline()
    out = pipeline.estimate(iris.IRImage(img_data=img, image_id=args.path, eye_side=EYE_SIDE[args.eye]))
    if out["error"]:
        print("Kodiranje NIJE uspjelo:", out["error"]["error_type"], "-", out["error"]["message"])

    trace = pipeline.call_trace
    saved = []

    # 1) maske segmentacije (izlaz neuronske mreže nakon binarizacije)
    seg = trace.get("segmentation_binarization")
    if seg is not None:
        geometry, noise = seg
        for name in ["pupil_mask", "iris_mask", "eyeball_mask"]:
            cv2.imwrite(str(out_dir / f"1_{name}.png"), to_png(getattr(geometry, name)))
            saved.append(f"1_{name}.png")
        cv2.imwrite(str(out_dir / "1_noise_mask_segmentacija.png"), to_png(noise.mask))
        saved.append("1_noise_mask_segmentacija.png")

    # 2) maska odsjaja (pikseli > 254)
    glare = trace.get("specular_reflection_detection")
    if glare is not None:
        cv2.imwrite(str(out_dir / "2_odsjaj_mask.png"), to_png(glare.mask))
        saved.append("2_odsjaj_mask.png")

    # 3) ukupna maska šuma (segmentacija + odsjaj)
    total = trace.get("noise_masks_aggregation")
    if total is not None:
        cv2.imwrite(str(out_dir / "3_ukupna_maska_suma.png"), to_png(total.mask))
        saved.append("3_ukupna_maska_suma.png")

    # 4) normalizirana šarenica i njezina maska (pravokutnik)
    norm = trace.get("normalization")
    if norm is not None:
        ni = norm.normalized_image
        ni = cv2.normalize(ni, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(str(out_dir / "4_normalizirana_sarenica.png"), ni)
        cv2.imwrite(str(out_dir / "4_normalizirana_maska.png"), to_png(norm.normalized_mask))
        saved += ["4_normalizirana_sarenica.png", "4_normalizirana_maska.png"]

    # 5) iris kod i maska bitova (za svaki od dva Gaborova filtra)
    if out["iris_template"] is not None:
        t = out["iris_template"]
        for i, (code, mask) in enumerate(zip(t.iris_codes, t.mask_codes)):
            # kod ima oblik (16, 256, 2): realni i imaginarni bit jedan ispod drugog
            code_img = np.concatenate([code[..., 0], code[..., 1]], axis=0)
            mask_img = np.concatenate([mask[..., 0], mask[..., 1]], axis=0)
            big = lambda a: cv2.resize(to_png(a), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out_dir / f"5_iris_kod_filtar{i + 1}.png"), big(code_img))
            cv2.imwrite(str(out_dir / f"5_maska_bitova_filtar{i + 1}.png"), big(mask_img))
            saved += [f"5_iris_kod_filtar{i + 1}.png", f"5_maska_bitova_filtar{i + 1}.png"]
            print(f"Filtar {i + 1}: valjanih bitova {mask.mean():.1%}")

    print(f"Spremljeno u {out_dir}:")
    for s in saved:
        print("  ", s)


if __name__ == "__main__":
    main()