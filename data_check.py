"""
Felles datakontroll for HRSID-prosjektet.

Leser ett eksisterende trenings- eller valideringsbilde fra en eksplisitt datarot,
skriver bilde-ID, bildestørrelse og COCO-fasitbokser. Kan tegne boksene på bildet
for visuell kontroll.

Kjøres fra valgfri arbeidsmappe med:
    python data_check.py --root <datarot> --image <filnavn> [--draw]

Eksempel på datarot (hovedmappen):
    python data_check.py --root "D:/koding/Svalbard prosjekter/Satellitt-og-Objekts-gjenkjennings-prosjekt-" --image P0001_3600_4400_4200_5000.jpg

Kontrollen endrer ikke datasettet.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser(description="Les ett bilde + COCO-fasit fra HRSID-datarot.")
    ap.add_argument("--root", required=True, help="Datarot: hovedmappen med data/")
    ap.add_argument("--image", required=True, help="Filnavn på bilde (f.eks. P0001_3600_4400_4200_5000.jpg)")
    ap.add_argument("--draw", action="store_true", help="Lagre bilde med tegnet bokser i reports/")
    args = ap.parse_args()

    root = Path(args.root)
    json_path = root / "data/raw/HRSID_JPG/annotations/train_test2017.json"
    img_dir = root / "data/processed/images"

    if not json_path.exists():
        print(f"FEIL: Fant ikke COCO-fil: {json_path}")
        return 1
    if not img_dir.exists():
        print(f"FEIL: Fant ikke bildemappe: {img_dir}")
        return 1

    print(f"Lesser COCO: {json_path}")
    with open(json_path, "rb") as f:
        coco = json.load(f)

    images = {img["file_name"]: img for img in coco["images"]}
    if args.image not in images:
        print(f"FEIL: Bilde ikke funnet i COCO: {args.image}")
        print("Tilgjengelige eksempler (de første 5):")
        for name in list(images.keys())[:5]:
            print(f"  {name}")
        return 1

    img_info = images[args.image]
    img_id = img_info["id"]
    h, w = img_info["height"], img_info["width"]

    # Finn gruppe (trening/validering/testing) basert på filnavn i listene
    group = None
    for grp_name, grp_list in [
        ("trening", root / "data/raw/bildelister/treningsbilderliste.txt"),
        ("validering", root / "data/raw/bildelister/valideringsbilderliste.txt"),
        ("testing", root / "data/raw/bildelister/testbilderliste.txt"),
    ]:
        if grp_list.exists():
            with open(grp_list, encoding="utf-8") as f:
                if args.image in [line.strip() for line in f]:
                    group = grp_name
                    break

    if group:
        img_path = img_dir / group / args.image
    else:
        # Søk i alle grupper
        for grp in ["trening", "validering", "testing"]:
            p = img_dir / grp / args.image
            if p.exists():
                img_path = p
                group = grp
                break
        else:
            print(f"FEIL: Bilde ikke funnet i noen gruppe under {img_dir}")
            return 1

    if not img_path.exists():
        print(f"FEIL: Bilde ikke funnt på disk: {img_path}")
        return 1

    # Finn COCO-bokser for dette bildet
    anns = [a for a in coco["annotations"] if a["image_id"] == img_id]
    boxes = [
        {
            "bbox": a["bbox"],  # [x_min, y_min, bredde, høyde]
            "area": a.get("area"),
            "category_id": a.get("category_id"),
        }
        for a in anns
    ]

    # Les bildet og bekreft størrelse
    img = Image.open(img_path)
    actual_w, actual_h = img.size
    if actual_w != w or actual_h != h:
        print(f"ADVARSEL: Størrelse i COCO ({w}×{h}) != faktisk bilde ({actual_w}×{actual_h})")
    else:
        print(f"Størrelse stemmer: {w}×{h}")

    # Skriv ut resultat
    print()
    print("=" * 60)
    print(f"Bilde-ID:     {img_id}")
    print(f"Filnavn:      {args.image}")
    print(f"Gruppe:       {group}")
    print(f"Bildestørrelse: {w}×{h}")
    print(f"Antall bokser: {len(boxes)}")
    print()
    if boxes:
        print("COCO-fasitbokser (format: [x_min, y_min, bredde, høyde]):")
        for i, b in enumerate(boxes):
            print(f"  Boks {i+1}: {b['bbox']}")
    else:
        print("Ingen fasitbokser for dette bildet.")
    print("=" * 60)

    # Valgfritt: tegn bokser og lagre
    if args.draw and boxes:
        reports_dir = Path("reports")
        reports_dir.mkdir(exist_ok=True)
        out_path = reports_dir / f"{Path(args.image).stem}_drawn.png"

        draw_img = img.copy()
        draw = ImageDraw.Draw(draw_img)

        for b in boxes:
            x_min, y_min, bw, bh = b["bbox"]
            x_max, y_max = x_min + bw, y_min + bh
            draw.rectangle([x_min, y_min, x_max, y_max], outline="red", width=2)

        draw_img.save(out_path)
        print(f"\nTegnet bilde lagret: {out_path}")

    return 0


if __name__ == "__main__":
    exit(main())