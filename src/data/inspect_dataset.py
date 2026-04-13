from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "eyes_disease" / "dataset"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
SAMPLED_PREVIEW_DIR = PROJECT_ROOT / "data" / "interim" / "sampled_preview"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def inspect_dataset() -> None:
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLED_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])

    class_counts = Counter()
    bad_files = []
    image_rows = []
    format_counts = Counter()
    mode_counts = Counter()
    size_counts = Counter()
    preview_done = set()

    for class_dir in class_dirs:
        class_name = class_dir.name
        for file_path in sorted(class_dir.rglob("*")):
            if not file_path.is_file():
                continue

            if file_path.suffix.lower() not in VALID_EXTENSIONS:
                bad_files.append([str(file_path), class_name, "unsupported_extension"])
                continue

            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img:
                    width, height = img.size
                    mode = img.mode
                    fmt = img.format

                class_counts[class_name] += 1
                format_counts[str(fmt)] += 1
                mode_counts[str(mode)] += 1
                size_counts[(width, height)] += 1

                image_rows.append(
                    [str(file_path), class_name, width, height, mode, fmt]
                )

                if class_name not in preview_done:
                    target = SAMPLED_PREVIEW_DIR / f"{class_name}{file_path.suffix.lower()}"
                    target.write_bytes(file_path.read_bytes())
                    preview_done.add(class_name)

            except (UnidentifiedImageError, OSError, ValueError) as e:
                bad_files.append([str(file_path), class_name, str(e)])

    total_images = sum(class_counts.values())

    with open(METADATA_DIR / "class_distribution.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "image_count", "percentage"])
        for cls, count in sorted(class_counts.items()):
            writer.writerow([cls, count, round(count / total_images * 100, 2)])

    with open(METADATA_DIR / "image_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_path", "class_name", "width", "height", "mode", "format"])
        writer.writerows(image_rows)

    with open(METADATA_DIR / "bad_images.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_path", "class_name", "reason"])
        writer.writerows(bad_files)

    print("\n=== DATASET INSPECTION SUMMARY ===")
    print(f"Dataset path: {DATASET_DIR}")
    print(f"Classes found: {len(class_counts)}")
    print(f"Valid images: {total_images}")
    print(f"Bad/unsupported files: {len(bad_files)}")

    print("\nClass distribution:")
    for cls, count in sorted(class_counts.items()):
        print(f"  - {cls}: {count} images ({round(count / total_images * 100, 2)}%)")

    print("\nTop image sizes:")
    for (w, h), count in size_counts.most_common(10):
        print(f"  - {w}x{h}: {count}")

    print("\nFormats:")
    for fmt, count in format_counts.items():
        print(f"  - {fmt}: {count}")

    print("\nModes:")
    for mode, count in mode_counts.items():
        print(f"  - {mode}: {count}")


if __name__ == "__main__":
    inspect_dataset()