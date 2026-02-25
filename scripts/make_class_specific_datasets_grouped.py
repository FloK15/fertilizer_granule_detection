from pathlib import Path
import random
import re
import os

# =========================
# SETTINGS
# =========================
SEED = 42
NEG_POS_RATIO_TRAIN = 2.0  # 2:1 negatives to positives (GROUP-level) for TRAIN only

# Class mapping in original dataset
CLASSES = {
    "white": 0,
    "red": 1,
    "brown": 2,
}

# Paths (adapt if needed)
PROJECT_ROOT = Path(".")
DATASET_ROOT = PROJECT_ROOT / "data" / "dataset"  # original dataset root
LABELS_SRC_DIR = DATASET_ROOT / "labels"          # flat labels (as you described)

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"  # where train.txt/val.txt/test.txt live
TRAIN_TXT = SPLITS_DIR / "train_v2.txt"
VAL_TXT   = SPLITS_DIR / "val_v2.txt"
TEST_TXT  = SPLITS_DIR / "test_v2.txt"

OUT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits_class"  # output split files here
OUT_DATA_DIR = PROJECT_ROOT / "data"  # will create data/dataset_red, data/dataset_white, ...

# If your split files contain paths like "images/train/XXX.jpg", keep them.
# If they contain only filenames "XXX.jpg", keep them.
# (script supports both)

# =========================
# HELPERS
# =========================

# Detect "__CC" or "__NC" suffix at end of stem (case-insensitive)
SUFFIX_RE = re.compile(r"__(CC|NC)$", re.IGNORECASE)

def read_split_list(txt_path: Path):
    lines = [l.strip() for l in txt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines

def image_stem(rel_image_path: str) -> str:
    """Return filename stem for split entry (handles paths or plain filenames)."""
    return Path(rel_image_path).stem

def group_id_from_stem(stem: str) -> str:
    """Group-ID = stem without trailing __CC/__NC (case-insensitive)."""
    return SUFFIX_RE.sub("", stem)

def label_path_from_split_entry(rel_image_path: str) -> Path:
    """Labels are flat: data/dataset/labels/<stem>.txt"""
    return LABELS_SRC_DIR / f"{image_stem(rel_image_path)}.txt"

def parse_yolo_labels(label_path: Path):
    """Return list of (cls:int, rest:list[str]) from YOLO txt. Missing file => empty."""
    if not label_path.exists():
        return []
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            cls = int(parts[0])
        except ValueError:
            continue
        rows.append((cls, parts[1:]))
    return rows

def keep_only_class_remap_to_zero(rows, target_cls: int):
    """Keep only target_cls, remap class id to 0."""
    out_lines = []
    for cls, rest in rows:
        if cls == target_cls:
            out_lines.append("0 " + " ".join(rest))
    return out_lines

def group_entries(split_entries):
    """
    Build mapping group_id -> list of split entries (strings as in txt),
    preserving full relative path (if present).
    """
    groups = {}
    for entry in split_entries:
        gid = group_id_from_stem(image_stem(entry))
        groups.setdefault(gid, []).append(entry)
    return groups

def group_is_positive(group_entries_list, target_cls: int) -> bool:
    """A group is positive if ANY image in the group has at least one target_cls label."""
    for entry in group_entries_list:
        lp = label_path_from_split_entry(entry)
        rows = parse_yolo_labels(lp)
        if any(cls == target_cls for cls, _ in rows):
            return True
    return False

def write_list(path: Path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(items) + "\n", encoding="utf-8")

def ensure_junction(dst: Path, src: Path):
    """
    Create a Windows directory junction dst -> src (no file copy).
    If it already exists, do nothing.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    # mklink /J "dst" "src"
    cmd = f'mklink /J "{dst}" "{src}"'
    print(f"[INFO] Creating junction: {cmd}")
    rc = os.system(cmd)
    if rc != 0:
        raise RuntimeError(
            "Failed to create junction. Try running the terminal as Administrator, "
            "or create it manually:\n" + cmd
        )

def write_dataset_yaml(out_yaml: Path, dataset_root: Path, split_train: Path, split_val: Path, split_test: Path, class_name: str):
    """
    Write a Ultralytics dataset yaml that uses:
      - path: data/dataset_<class>
      - train/val/test: relative paths to split files
    Images are under dataset_root/images (junction), labels under dataset_root/labels.
    """
    # Make split paths relative to yaml file location (usually project root), keep simple:
    content = f"""# Auto-generated class-specific dataset
path: {dataset_root.as_posix()}

train: {split_train.as_posix()}
val: {split_val.as_posix()}
test: {split_test.as_posix()}

nc: 1
names:
  0: {class_name}
"""
    out_yaml.write_text(content, encoding="utf-8")

# =========================
# MAIN
# =========================
def build_for_class(class_name: str, target_cls: int, train_entries, val_entries, test_entries):
    random.seed(SEED)

    train_groups = group_entries(train_entries)
    val_groups   = group_entries(val_entries)
    test_groups  = group_entries(test_entries)

    # Determine pos/neg groups in TRAIN
    train_pos_gids = []
    train_neg_gids = []
    for gid, entries in train_groups.items():
        if group_is_positive(entries, target_cls):
            train_pos_gids.append(gid)
        else:
            train_neg_gids.append(gid)

    # Downsample negative groups in TRAIN only
    max_neg = int(len(train_pos_gids) * NEG_POS_RATIO_TRAIN)
    if max_neg < len(train_neg_gids):
        train_neg_gids = random.sample(train_neg_gids, max_neg)

    # Expand back to image entries
    train_selected = []
    for gid in train_pos_gids + train_neg_gids:
        train_selected.extend(train_groups[gid])

    # Keep VAL and TEST unchanged (honest evaluation)
    val_selected = val_entries[:]
    test_selected = test_entries[:]

    # Write split files
    OUT_SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_out = OUT_SPLITS_DIR / f"train_{class_name}.txt"
    val_out   = OUT_SPLITS_DIR / f"val_{class_name}.txt"
    test_out  = OUT_SPLITS_DIR / f"test_{class_name}.txt"

    # sort for stability
    write_list(train_out, sorted(train_selected))
    write_list(val_out,   sorted(val_selected))
    write_list(test_out,  sorted(test_selected))

    # Prepare dataset root
    dataset_root = OUT_DATA_DIR / f"dataset_{class_name}"
    labels_out_dir = dataset_root / "labels"
    labels_out_dir.mkdir(parents=True, exist_ok=True)

    # Images junction
    ensure_junction(dataset_root / "images", DATASET_ROOT / "images")

    # Create filtered labels for ALL used images (train+val+test)
    all_used = set(train_selected) | set(val_selected) | set(test_selected)
    written = 0
    missing = 0
    kept_boxes = 0

    for entry in all_used:
        src_label = label_path_from_split_entry(entry)
        rows = parse_yolo_labels(src_label)
        if not src_label.exists():
            missing += 1

        out_lines = keep_only_class_remap_to_zero(rows, target_cls)
        kept_boxes += len(out_lines)

        out_label_path = labels_out_dir / f"{image_stem(entry)}.txt"
        out_label_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
        written += 1

    # Write dataset yaml
    out_yaml = OUT_DATA_DIR / f"dataset_{class_name}.yaml"
    write_dataset_yaml(out_yaml, dataset_root, train_out, val_out, test_out, class_name)

    print(f"\n=== {class_name.upper()} dataset created ===")
    print(f"Train groups: pos={len(train_pos_gids)} neg_used={len(train_neg_gids)}  (neg:pos capped at {NEG_POS_RATIO_TRAIN}:1)")
    print(f"Train images: {len(train_selected)} | Val images: {len(val_selected)} | Test images: {len(test_selected)}")
    print(f"Labels written: {written} (missing source labels: {missing}) | Kept boxes total: {kept_boxes}")
    print(f"Dataset root: {dataset_root}")
    print(f"YAML: {out_yaml}")

def main():
    # Sanity checks
    for p in [TRAIN_TXT, VAL_TXT, TEST_TXT]:
        if not p.exists():
            raise FileNotFoundError(f"Missing split file: {p}")

    train_entries = read_split_list(TRAIN_TXT)
    val_entries   = read_split_list(VAL_TXT)
    test_entries  = read_split_list(TEST_TXT)

    print("=== Building class-specific datasets (group-consistent) ===")
    print(f"Splits loaded: train={len(train_entries)} val={len(val_entries)} test={len(test_entries)}")
    print(f"Labels source (flat): {LABELS_SRC_DIR}")
    print(f"Output splits: {OUT_SPLITS_DIR}")
    print(f"Output datasets under: {OUT_DATA_DIR}\n")

    for cname, cid in CLASSES.items():
        build_for_class(cname, cid, train_entries, val_entries, test_entries)

    print("\nDone.")

if __name__ == "__main__":
    main()