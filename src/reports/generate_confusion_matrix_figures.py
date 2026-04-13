from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

CLASS_NAMES = ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_confusion_matrix(csv_path: Path) -> np.ndarray:
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                rows.append([int(float(x)) for x in row])
    return np.array(rows, dtype=int)


def plot_confusion_matrix(cm: np.ndarray, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm)

    ax.set_xticks(np.arange(len(CLASS_NAMES)))
    ax.set_yticks(np.arange(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    threshold = cm.max() / 2 if cm.size else 0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=10,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    ensure_dirs()

    file_map = {
        "confusion_matrix_custom_cnn.csv": "figure_4_10_confusion_matrix_custom_cnn.png",
        "confusion_matrix_vgg16.csv": "figure_4_11_confusion_matrix_vgg16.png",
        "confusion_matrix_resnet50.csv": "figure_4_12_confusion_matrix_resnet50.png",
        "confusion_matrix_efficientnet.csv": "figure_4_13_confusion_matrix_efficientnet.png",
        "confusion_matrix_densenet121.csv": "figure_4_14_confusion_matrix_densenet121.png",
    }

    for csv_name, figure_name in file_map.items():
        csv_path = RESULTS_DIR / csv_name
        if not csv_path.exists():
            print(f"Skipping missing file: {csv_path}")
            continue

        cm = load_confusion_matrix(csv_path)
        model_name = csv_name.replace("confusion_matrix_", "").replace(".csv", "").replace("_", " ").title()
        output_path = FIGURES_DIR / figure_name

        plot_confusion_matrix(
            cm=cm,
            title=f"Confusion Matrix: {model_name}",
            output_path=output_path,
        )
        print(f"Generated: {output_path}")


if __name__ == "__main__":
    main()