"""Audit all images inside archive (1).zip before building the training dataset."""

from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageFile

# Keep strict truncation check first; record truncated images separately
ImageFile.LOAD_TRUNCATED_IMAGES = False

ZIP_PATH = Path(r"c:\Users\loq\Downloads\archive (1).zip")
OUTPUT_REPORT = Path(r"C:\Users\loq\.gemini\antigravity\scratch\ml-image-dataset\reports\audit_report.json")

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


def main() -> None:
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    source_counts = Counter()
    class_counts = Counter()
    format_counts = Counter()
    mode_counts = Counter()
    corrupt_files = []
    tiny_files = []
    sha_to_entries: dict[str, list[tuple[str, str]]] = defaultdict(list)
    widths: list[int] = []
    heights: list[int] = []
    unlabeled_test = []

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        print(f"Total file entries in zip: {len(infos)}")

        for idx, info in enumerate(infos, 1):
            norm_name = info.filename.replace("\\", "/")
            parts = norm_name.split("/")
            folder = "/".join(parts[:-1])

            if folder == "test/test/classify":
                unlabeled_test.append(norm_name)
                continue

            cls = CLASS_MAP.get(folder)
            if cls is None:
                print(f"Skipping unknown folder: {norm_name}")
                continue

            source_counts[folder] += 1
            raw = zf.read(info.filename)
            sha = hashlib.sha256(raw).hexdigest()
            sha_to_entries[sha].append((cls, norm_name))

            try:
                with Image.open(io.BytesIO(raw)) as img:
                    fmt = img.format or "UNKNOWN"
                    mode = img.mode
                    w, h = img.size
                    img.load()
                format_counts[fmt] += 1
                mode_counts[mode] += 1
                class_counts[cls] += 1
                widths.append(w)
                heights.append(h)
                if w < 32 or h < 32:
                    tiny_files.append({"entry": norm_name, "size": [w, h], "class": cls})
            except Exception as exc:
                corrupt_files.append({"entry": norm_name, "class": cls, "error": str(exc)})

            if idx % 5000 == 0:
                print(f"Processed {idx}/{len(infos)}...")

    within_class_dups = 0
    cross_class_dups = []
    unique_valid_shas = 0

    for sha, items in sha_to_entries.items():
        classes = {c for c, _ in items}
        if len(items) > 1:
            if len(classes) == 1:
                within_class_dups += len(items) - 1
            else:
                cross_class_dups.append({"sha256": sha, "items": items})
        unique_valid_shas += 1

    widths_sorted = sorted(widths)
    heights_sorted = sorted(heights)

    report = {
        "zip_path": str(ZIP_PATH),
        "total_entries": sum(source_counts.values()) + len(unlabeled_test),
        "source_folder_counts": dict(source_counts),
        "valid_counts_by_class_before_dedup": dict(class_counts),
        "corrupt_count": len(corrupt_files),
        "corrupt_files_sample": corrupt_files[:25],
        "tiny_files_lt_32px_count": len(tiny_files),
        "tiny_files_sample": tiny_files[:25],
        "formats": dict(format_counts),
        "modes": dict(mode_counts),
        "unique_sha256_count": unique_valid_shas,
        "within_class_exact_duplicates": within_class_dups,
        "cross_class_exact_duplicates_count": len(cross_class_dups),
        "cross_class_exact_duplicates_sample": cross_class_dups[:25],
        "unlabeled_test_count": len(unlabeled_test),
        "dimensions": {
            "min_w": widths_sorted[0] if widths_sorted else 0,
            "median_w": widths_sorted[len(widths_sorted) // 2] if widths_sorted else 0,
            "max_w": widths_sorted[-1] if widths_sorted else 0,
            "min_h": heights_sorted[0] if heights_sorted else 0,
            "median_h": heights_sorted[len(heights_sorted) // 2] if heights_sorted else 0,
            "max_h": heights_sorted[-1] if heights_sorted else 0,
        },
    }

    OUTPUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
