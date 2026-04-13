from __future__ import annotations

import csv
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "eyes_disease" / "dataset"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42


def reset_processed_dirs() -> None:
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    for split in ["train", "val", "test"]:
        (PROCESSED_DIR / split).mkdir(parents=True, exist_ok=True)


def copy_files(files: list[Path], split_name: str, class_name: str) -> None:
    target_dir = PROCESSED_DIR / split_name / class_name
    target_dir.mkdir(parents=True, exist_ok=True)

    for file_path in files:
        shutil.copy2(file_path, target_dir / file_path.name)


def main() -> None:
    reset_processed_dirs()
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = [["split", "class_name", "count"]]

    for class_dir in sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()]):
        class_name = class_dir.name
        files = sorted([p for p in class_dir.iterdir() if p.is_file()])

        train_files, temp_files = train_test_split(
            files,
            test_size=(1 - TRAIN_RATIO),
            random_state=SEED,
            shuffle=True,
        )

        val_relative = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
        val_files, test_files = train_test_split(
            temp_files,
            test_size=(1 - val_relative),
            random_state=SEED,
            shuffle=True,
        )

        copy_files(train_files, "train", class_name)
        copy_files(val_files, "val", class_name)
        copy_files(test_files, "test", class_name)

        summary_rows.extend([
            ["train", class_name, len(train_files)],
            ["val", class_name, len(val_files)],
            ["test", class_name, len(test_files)],
        ])

    with open(METADATA_DIR / "split_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(summary_rows)

    print("Dataset successfully split into train / val / test.")
    print(f"Saved split summary to: {METADATA_DIR / 'split_summary.csv'}")


if __name__ == "__main__":
    main()
