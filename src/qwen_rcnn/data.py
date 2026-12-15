"""
Dataklient for HRSID — Qwen-sporet.

Kobler filnavn til COCO image_id og fasitbokser fra den felles
train_test2017.json, uten å skrive til eller endre datasettet.

Rådata ligger under --project-root (hovedmappen):
  data/raw/HRSID_JPG/JPEGImages/         bilder
  data/raw/HRSID_JPG/annotations/train_test2017.json   COCO-fasit
  data/raw/bildelister/*.txt             fordelingslister (fasit for grupper)
"""

from pathlib import Path

from PIL import Image


class HRSSIDataset:
    """Lesekunnskap om HRSID via en eksplisitt prosjekterot.

    parameter image_root: sti til JPEGImages (valgfri; default er
        <project_root>/data/raw/HRSID_JPG/JPEGImages).
    """

    def __init__(self, project_root, split="train", image_root=None):
        self.project_root = Path(project_root)
        if split not in ("train", "val"):
            raise ValueError("split må være 'train' eller 'val' (test holdes av).")

        # COCO-fil med alle bilder/bokser.
        json_path = self.project_root / "data/raw/HRSID_JPG/annotations/train_test2017.json"
        if not json_path.exists():
            raise FileNotFoundError(f"COCO-fil ikke funnet: {json_path}")
        import json
        with open(json_path, "rb") as f:
            coco = json.load(f)

        # Bildeliste for valgt gruppe er fasit for hvilke filer som inngår.
        liste_navn = {"train": "treningsbilderliste.txt", "val": "valideringsbilderliste.txt"}
        liste_path = self.project_root / "data/raw/bildelister" / liste_navn[split]
        if not liste_path.exists():
            raise FileNotFoundError(f"Bildeliste ikke funnet: {liste_path}")
        with open(liste_path, encoding="utf-8") as f:
            filenames = [line.strip() for line in f if line.strip()]

        # Slå opp hver fil i COCO: image_id og fasitbokser.
        images_by_name = {img["file_name"]: img for img in coco["images"]}
        anns_by_image = {}
        for ann in coco["annotations"]:
            anns_by_image.setdefault(ann["image_id"], []).append(ann)

        self.samples = []
        missing = 0
        for name in filenames:
            info = images_by_name.get(name)
            if info is None:
                missing += 1
                continue
            boxes = []
            for ann in anns_by_image.get(info["id"], []):
                x, y, w, h = ann["bbox"]  # COCO: [x_min, y_min, bredde, høyde]
                boxes.append([float(x), float(y), float(w), float(h)])
            self.samples.append({
                "file_name": name,
                "image_id": info["id"],
                "width": info["width"],
                "height": info["height"],
                "boxes": boxes,
            })

        # Bildet leses fra rådomainen (JPEGImages), ikke de flytta kopiene.
        self.image_root = Path(image_root) if image_root else (
            self.project_root / "data/raw/HRSID_JPG/JPEGImages"
        )
        self._coco = coco  # beholdes til eventuelle feltbehov

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        img_path = self.image_root / sample["file_name"]
        image = Image.open(img_path).convert("RGB")
        actual = image.size  # (bredde, høyde)
        if actual != (sample["width"], sample["height"]):
            raise ValueError(
                f"{sample['file_name']}: COCO-størrelse "
                f"{sample['width']}x{sample['height']} != faktisk {actual[0]}x{actual[1]}"
            )
        return {
            "file_name": sample["file_name"],
            "image_id": sample["image_id"],
            "image": image,
            "boxes": sample["boxes"],  # list av [x_min, y_min, w, h] i bildepiksler
        }

    def first_sample_summary(self):
        """Brukes for trinn 1: ett oppførings oppsummering uten bildedekoding."""
        s = self.samples[0]
        return (f"filnavn={s['file_name']}  image_id={s['image_id']}  "
                f"størrelse={s['width']}x{s['height']}  antall_bokser={len(s['boxes'])}")