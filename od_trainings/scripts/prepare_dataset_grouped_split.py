from pathlib import Path
import random
import shutil
import re

SEED = 42
random.seed(SEED)

# Ordner mit images und labels
SOURCES = [
    {"code": "ALL", "images": r"D:\Masterarbeit\dataset\images", "labels": r"D:\Masterarbeit\dataset\labels"},
]

# Split-Anteile
TRAIN_FRAC = 0.80
VAL_FRAC   = 0.10
TEST_FRAC  = 0.10

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Dateiname: PREFIX + NUMBER, z.B. HCC122 oder EDNC045
# -> prefix ist HCC/HNC/KCC/.../ZNC, number ist 122/045/...
FILENAME_RE = re.compile(r"^(?P<prefix>HCC|HNC|KCC|KNC|EDCC|EDNC|ENCC|ENNC|ZCC|ZNC)(?P<num>\d+)$", re.IGNORECASE)

def is_positive_label(txt_path: Path) -> bool:
    """Positive wenn mind. eine Zeile (ein Objekt) vorhanden ist."""
    if not txt_path.exists():
        return False
    content = txt_path.read_text(encoding="utf-8").strip()
    return len(content) > 0

def copy_pair(img_path: Path, lbl_path: Path, out_images: Path, out_labels: Path, new_stem: str):
    out_img = out_images / f"{new_stem}{img_path.suffix.lower()}"
    out_lbl = out_labels / f"{new_stem}.txt"
    shutil.copy2(img_path, out_img)
    # Label: wenn fehlt → leere Datei (negative sample)
    if lbl_path.exists():
        shutil.copy2(lbl_path, out_lbl)
    else:
        out_lbl.write_text("", encoding="utf-8")
    return out_img

def main():
    project_root = Path(__file__).resolve().parents[1]
    out_images = project_root / "data" / "dataset" / "images"
    out_labels = project_root / "data" / "dataset" / "labels"
    splits_dir = project_root / "data" / "splits"
    dataset_yaml = project_root / "data" / "dataset.yaml"

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # group_key = VAR+NUM  (z.B. H122, ED045)
    # group contains items: each is (variant, prefix, num, img_path, lbl_path)
    groups = {}

    # 1) Einsammeln
    for src in SOURCES:
        img_dir = Path(src["images"])
        lbl_dir = Path(src["labels"])

        if not img_dir.exists():
            raise FileNotFoundError(f"Images folder not found: {img_dir}")
        if not lbl_dir.exists():
            raise FileNotFoundError(f"Labels folder not found: {lbl_dir}")

        for img in img_dir.iterdir():
            if img.suffix.lower() not in IMG_EXTS:
                continue

            m = FILENAME_RE.match(img.stem)
            if not m:
                continue

            prefix = m.group("prefix").upper()  # ✅ z.B. HCC, EDNC, ...
            num = m.group("num")
            variant = prefix.replace("CC", "").replace("NC", "")  # ✅ H, K, ED, EN, Z

            gkey = f"{variant}{num}"  # ✅ z.B. H122 (damit sind es immer 2 Bilder pro Gruppe)

            lbl = lbl_dir / f"{img.stem}.txt"
            groups.setdefault(gkey, []).append((variant, prefix, num, img, lbl))


    if not groups:
        raise SystemExit("Keine Gruppen gefunden. Prüfe FOLDER-Pfade und Dateinamen-Schema (z.B. HCC122.jpg).")

    # 2) Kopieren in dataset/ und pro Gruppe Positiv/Negativ bestimmen
    # Zusätzlich eine Liste pro Variante und Pos/Neg für stratifizierten Split
    # buckets[(variant, is_pos)] = [group_key, ...]
    buckets = {}

    # Für train/val/test txt  Bildpfade (relativ zu data/)
    # Wir speichern später pro group die relativen Bildpfade, die in den Split gehören.
    group_to_rel_imagepaths = {}
    group_is_pos = {}
    group_variant = {}

    for gkey, items in groups.items():
        # gkey z.B. H122
        # Gruppe ist positiv, wenn irgendein Label in CC oder NC non-empty ist
        pos = any(is_positive_label(lbl) for *_, lbl in items)
        group_is_pos[gkey] = pos

        # variant aus erstem item
        variant = items[0][0]
        group_variant[gkey] = variant

        # Kopieren: wir nehmen alle Items, die existieren (typisch 2: CC+NC)
        rels = []
        for (variant, prefix, num, img, lbl) in items:
            # neuer Name eindeutig: H__122__CC oder ED__045__NC
            cc_or_nc = "CC" if prefix.endswith("CC") else "NC"
            new_stem = f"{variant}__{num}__{cc_or_nc}"
            out_img = copy_pair(img, lbl, out_images, out_labels, new_stem)

            # YOLO split files referenzieren Bildpfade relativ zu "path: data"
            rels.append((Path("data") / "dataset" / "images" / out_img.name).as_posix())


        group_to_rel_imagepaths[gkey] = rels

        buckets.setdefault((variant, pos), []).append(gkey)

    # 3) Stratifizierter Split innerhalb jeder Variante UND Pos/Neg
    train_groups, val_groups, test_groups = [], [], []

    for (variant, pos), gkeys in buckets.items():
        gkeys = sorted(gkeys)  # stabil
        random.shuffle(gkeys)  # reproduzierbar durch seed

        n = len(gkeys)
        n_train = int(TRAIN_FRAC * n)
        n_val = int(VAL_FRAC * n)
        # rest = test
        train_groups += gkeys[:n_train]
        val_groups += gkeys[n_train:n_train + n_val]
        test_groups += gkeys[n_train + n_val:]

    # 4) In Split-Dateien schreiben (als Bildlisten)
    def expand(groups_list):
        out = []
        for g in groups_list:
            out.extend(group_to_rel_imagepaths[g])
        return out

    train_imgs = expand(train_groups)
    val_imgs = expand(val_groups)
    test_imgs = expand(test_groups)

    (splits_dir / "train.txt").write_text("\n".join(train_imgs) + "\n", encoding="utf-8")
    (splits_dir / "val.txt").write_text("\n".join(val_imgs) + "\n", encoding="utf-8")
    (splits_dir / "test.txt").write_text("\n".join(test_imgs) + "\n", encoding="utf-8")

    # 5) dataset.yaml schreiben (Klassen bitte an dein finales Schema anpassen!)
    # Du hattest: 0=white, 1=red, 2=brown
    yaml = """# Reproducible YOLO dataset config
path: .
train: data/splits/train.txt
val: data/splits/val.txt
test: data/splits/test.txt

names:
  0: white
  1: red
  2: brown
"""
    dataset_yaml.write_text(yaml, encoding="utf-8")

    # 6) Kurzer Report
    def count_pos(groups_list):
        return sum(1 for g in groups_list if group_is_pos[g])

    print("=== Dataset prepared ===")
    print(f"Groups total: {len(groups)}")
    print(f"Train groups: {len(train_groups)} (pos {count_pos(train_groups)})")
    print(f"Val groups:   {len(val_groups)} (pos {count_pos(val_groups)})")
    print(f"Test groups:  {len(test_groups)} (pos {count_pos(test_groups)})")
    print(f"Images total copied: {len(train_imgs) + len(val_imgs) + len(test_imgs)}")
    print(f"Wrote: {dataset_yaml}")
    print("Done.")

if __name__ == "__main__":
    if not SOURCES:
        raise SystemExit("Bitte SOURCES oben befüllen (deine 10 Ordnerpfade).")
    main()
