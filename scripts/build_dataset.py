"""Build a cleaned, deduplicated, stratified ML image dataset from archive (1).zip."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split

ImageFile.LOAD_TRUNCATED_IMAGES = False

ZIP_PATH = Path(r"c:\Users\loq\Downloads\archive (1).zip")
PROJECT_DIR = Path(r"C:\Users\loq\.gemini\antigravity\scratch\ml-image-dataset")
DATA_DIR = PROJECT_DIR / "data"
MANIFESTS_DIR = PROJECT_DIR / "manifests"
REPORTS_DIR = PROJECT_DIR / "reports"

RANDOM_SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

CLASS_MAP = {
    "images/images/architecure": "architecture",
    "images/images/art and culture": "art_and_culture",
    "images/images/food and d rinks": "food_and_drinks",
    "images/images/travel and  adventure": "travel_and_adventure",
    "validation/validation/architecture": "architecture",
    "validation/validation/art and culture": "art_and_culture",
    "validation/validation/food": "food_and_drinks",
    "validation/validation/travel and adventure": "travel_and_adventure",
}

CLASSES = sorted(set(CLASS_MAP.values()))
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}


def _composite_to_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image mode cleanly to 3-channel RGB."""
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


def _prepare_clean_bytes(raw: bytes, orig_ext: str) -> tuple[bytes, str, str, int, int, bool]:
    """Validate and standardize image bytes for ML frameworks.

    Returns (out_bytes, out_ext, final_format, width, height, was_converted).
    """
    with Image.open(io.BytesIO(raw)) as img:
        fmt = (img.format or "").upper()
        mode = img.mode
        w, h = img.size
        img.load()

        ext_lower = orig_ext.lower()
        is_direct_jpeg = fmt == "JPEG" and mode == "RGB" and ext_lower in {".jpg", ".jpeg"}
        is_direct_png = fmt == "PNG" and mode in {"RGB", "RGBA"} and ext_lower == ".png"

        if is_direct_jpeg:
            return raw, ".jpg", "JPEG", w, h, False
        if is_direct_png and mode == "RGB":
            return raw, ".png", "PNG", w, h, False

        rgb = _composite_to_rgb(img)
        buf = io.BytesIO()
        if fmt == "PNG" and mode == "RGBA":
            rgb.save(buf, format="PNG", optimize=False)
            return buf.getvalue(), ".png", "PNG", w, h, True
        rgb.save(buf, format="JPEG", quality=95)
        return buf.getvalue(), ".jpg", "JPEG", w, h, True


def main() -> None:
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        for cls in CLASSES:
            (DATA_DIR / split / cls).mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "unlabeled_predict").mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    records: list[dict] = []
    unlabeled_entries: list[str] = []
    skipped_duplicates = 0
    skipped_corrupt = 0
    converted_count = 0

    print("Step 1/3: Scanning zip entries and deduplicating...", flush=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        total = len(infos)

        for idx, info in enumerate(infos, 1):
            norm_name = info.filename.replace("\\", "/")
            parts = norm_name.split("/")
            folder = "/".join(parts[:-1])

            if folder == "test/test/classify":
                unlabeled_entries.append(norm_name)
                continue

            cls = CLASS_MAP.get(folder)
            if cls is None:
                continue

            raw = zf.read(info.filename)
            raw_sha = hashlib.sha256(raw).hexdigest()
            if raw_sha in seen_hashes:
                skipped_duplicates += 1
                continue

            try:
                with Image.open(io.BytesIO(raw)) as img:
                    fmt = (img.format or "").upper()
                    mode = img.mode
                    w, h = img.size
                    img.load()
            except Exception:
                skipped_corrupt += 1
                continue

            seen_hashes.add(raw_sha)
            records.append(
                {
                    "zip_entry": info.filename,
                    "norm_entry": norm_name,
                    "class_name": cls,
                    "class_id": CLASS_TO_ID[cls],
                    "raw_sha256": raw_sha,
                    "orig_format": fmt,
                    "orig_mode": mode,
                    "width": w,
                    "height": h,
                }
            )

            if idx % 5000 == 0:
                print(f"  Scanned {idx}/{total} entries (unique valid: {len(records)})", flush=True)

        print(f"Unique valid labeled images: {len(records)} | Duplicates skipped: {skipped_duplicates} | Corrupt skipped: {skipped_corrupt}", flush=True)

        # Stratified 80 / 10 / 10 split
        labels = [r["class_id"] for r in records]
        indices = list(range(len(records)))

        train_idx, temp_idx = train_test_split(
            indices,
            test_size=(VAL_RATIO + TEST_RATIO),
            random_state=RANDOM_SEED,
            stratify=labels,
        )
        temp_labels = [labels[i] for i in temp_idx]
        val_rel = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=val_rel,
            random_state=RANDOM_SEED,
            stratify=temp_labels,
        )

        split_by_idx: dict[int, str] = {}
        for i in train_idx:
            split_by_idx[i] = "train"
        for i in val_idx:
            split_by_idx[i] = "val"
        for i in test_idx:
            split_by_idx[i] = "test"

        print("Step 2/3: Extracting & standardizing split images...", flush=True)
        manifest_rows: list[dict] = []
        split_class_counts: dict[str, Counter] = defaultdict(Counter)
        final_hashes: dict[str, set[str]] = defaultdict(set)

        for idx, rec in enumerate(records, 1):
            split = split_by_idx[idx - 1]
            cls = rec["class_name"]
            raw = zf.read(rec["zip_entry"])
            orig_ext = Path(rec["norm_entry"]).suffix
            out_bytes, out_ext, final_fmt, w, h, converted = _prepare_clean_bytes(raw, orig_ext)
            if converted:
                converted_count += 1

            out_sha = hashlib.sha256(out_bytes).hexdigest()
            final_hashes[split].add(out_sha)

            filename = f"{cls[:4]}_{rec['raw_sha256'][:12]}{out_ext}"
            rel_path = f"data/{split}/{cls}/{filename}"
            out_path = PROJECT_DIR / rel_path
            out_path.write_bytes(out_bytes)

            split_class_counts[split][cls] += 1
            manifest_rows.append(
                {
                    "filepath": rel_path,
                    "split": split,
                    "class_name": cls,
                    "class_id": rec["class_id"],
                    "width": w,
                    "height": h,
                    "format": final_fmt,
                    "sha256": out_sha,
                    "original_zip_entry": rec["norm_entry"],
                }
            )

            if idx % 5000 == 0:
                print(f"  Written {idx}/{len(records)} images...", flush=True)

        print("Step 3/3: Extracting unlabeled prediction samples & writing manifests...", flush=True)
        unlabeled_rows = []
        for entry in sorted(unlabeled_entries):
            raw = zf.read(entry)
            orig_ext = Path(entry).suffix
            out_bytes, out_ext, final_fmt, w, h, _ = _prepare_clean_bytes(raw, orig_ext)
            stem = Path(entry).stem
            rel_path = f"data/unlabeled_predict/{stem}{out_ext}"
            (PROJECT_DIR / rel_path).write_bytes(out_bytes)
            unlabeled_rows.append(
                {
                    "filepath": rel_path,
                    "width": w,
                    "height": h,
                    "format": final_fmt,
                    "original_zip_entry": entry,
                }
            )

    # Write CSV manifests
    fieldnames = [
        "filepath",
        "split",
        "class_name",
        "class_id",
        "width",
        "height",
        "format",
        "sha256",
        "original_zip_entry",
    ]

    with (MANIFESTS_DIR / "all_samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    for split in ("train", "val", "test"):
        rows = [r for r in manifest_rows if r["split"] == split]
        with (MANIFESTS_DIR / f"{split}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    with (MANIFESTS_DIR / "unlabeled_predict.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "width", "height", "format", "original_zip_entry"])
        writer.writeheader()
        writer.writerows(unlabeled_rows)

    label_map = {
        "classes": CLASSES,
        "class_to_id": CLASS_TO_ID,
        "id_to_class": {str(v): k for k, v in CLASS_TO_ID.items()},
    }
    (MANIFESTS_DIR / "label_map.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")

    summary = {
        "random_seed": RANDOM_SEED,
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "total_unique_labeled": len(manifest_rows),
        "skipped_exact_duplicates": skipped_duplicates,
        "skipped_corrupt": skipped_corrupt,
        "standardized_to_rgb_count": converted_count,
        "unlabeled_predict_count": len(unlabeled_rows),
        "splits": {s: dict(split_class_counts[s]) for s in ("train", "val", "test")},
        "split_totals": {s: sum(split_class_counts[s].values()) for s in ("train", "val", "test")},
        "leakage_check": {
            "train_val_overlap": len(final_hashes["train"] & final_hashes["val"]),
            "train_test_overlap": len(final_hashes["train"] & final_hashes["test"]),
            "val_test_overlap": len(final_hashes["val"] & final_hashes["test"]),
        },
    }
    (REPORTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Dataset build complete!", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
