from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
RAW_DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "eyes_disease" / "dataset"
PREVIEW_DIR = PROJECT_ROOT / "data" / "interim" / "sampled_preview"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def read_class_distribution() -> List[Tuple[str, int, float]]:
    path = METADATA_DIR / "class_distribution.csv"
    rows: List[Tuple[str, int, float]] = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                (
                    row["class_name"],
                    int(row["image_count"]),
                    float(row["percentage"]),
                )
            )
    return rows


def read_metrics_summary() -> List[dict]:
    path = RESULTS_DIR / "metrics_summary.csv"
    rows: List[dict] = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {
                "model": row["model"],
                "accuracy": float(row["accuracy"]) if row["accuracy"] else None,
                "precision": float(row["precision"]) if row["precision"] else None,
                "recall": float(row["recall"]) if row["recall"] else None,
                "f1_score": float(row["f1_score"]) if row["f1_score"] else None,
                "auroc": float(row["auroc"]) if row["auroc"] else None,
            }
            rows.append(cleaned)

    return rows


def save_class_distribution_chart() -> None:
    rows = read_class_distribution()
    classes = [r[0].replace("_", " ").title() for r in rows]
    counts = [r[1] for r in rows]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(classes, counts)
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.title("Class Distribution of the Raw Dataset")

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "figure_4_1_class_distribution.png", dpi=300)
    plt.close()


def find_sample_image_for_class(class_name: str) -> Path:
    class_dir = RAW_DATASET_DIR / class_name
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    for file_path in sorted(class_dir.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in exts:
            return file_path

    raise FileNotFoundError(f"No sample image found for class: {class_name}")


def save_sample_images_grid() -> None:
    class_names = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
    figure, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for ax, class_name in zip(axes, class_names):
        image_path = find_sample_image_for_class(class_name)
        img = Image.open(image_path).convert("RGB")
        ax.imshow(img)
        ax.set_title(class_name.replace("_", " ").title())
        ax.axis("off")

    plt.suptitle("Representative Sample Images from the Four Classes", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "figure_4_2_sample_images.png", dpi=300, bbox_inches="tight")
    plt.close()


def wrap_text(text: str, width: int = 22) -> str:
    words = text.split()
    lines = []
    current = []

    for word in words:
        trial = " ".join(current + [word])
        if len(trial) <= width:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]

    if current:
        lines.append(" ".join(current))

    return "\n".join(lines)


def save_workflow_diagram() -> None:
    steps = [
        "Raw Dataset",
        "Dataset Inspection",
        "Preprocessing and Resizing",
        "Train / Validation / Test Split",
        "Model Training",
        "Evaluation and Comparison",
    ]

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis("off")

    x_positions = [0.08, 0.25, 0.42, 0.60, 0.77, 0.92]
    y = 0.5
    box_width = 0.13
    box_height = 0.22

    for i, (x, step) in enumerate(zip(x_positions, steps)):
        rect = plt.Rectangle(
            (x - box_width / 2, y - box_height / 2),
            box_width,
            box_height,
            fill=False,
            linewidth=1.5,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        ax.text(
            x,
            y,
            wrap_text(step),
            ha="center",
            va="center",
            fontsize=10,
            transform=ax.transAxes,
        )

        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x_positions[i + 1] - box_width / 2, y),
                xytext=(x + box_width / 2, y),
                xycoords=ax.transAxes,
                textcoords=ax.transAxes,
                arrowprops=dict(arrowstyle="->", lw=1.5),
            )

    plt.title("Preprocessing, Training, and Evaluation Workflow", pad=20)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "figure_4_3_workflow.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_model_performance_chart() -> None:
    rows = read_metrics_summary()
    metric_names = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-score"]

    models = [row["model"].replace("_", " ").title() for row in rows]
    values = [[row[m] if row[m] is not None else 0.0 for row in rows] for m in metric_names]

    x = list(range(len(models)))
    width = 0.18
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    plt.figure(figsize=(10, 6))

    for metric_vals, label, offset in zip(values, metric_labels, offsets):
        shifted_x = [i + offset for i in x]
        plt.bar(shifted_x, metric_vals, width=width, label=label)

    plt.xticks(x, models, rotation=15)
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Comparative Performance of the Five Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "figure_4_9_model_performance_comparison.png", dpi=300)
    plt.close()


def main() -> None:
    ensure_dirs()
    save_class_distribution_chart()
    save_sample_images_grid()
    save_workflow_diagram()
    save_model_performance_chart()

    print("Generated:")
    print(FIGURES_DIR / "figure_4_1_class_distribution.png")
    print(FIGURES_DIR / "figure_4_2_sample_images.png")
    print(FIGURES_DIR / "figure_4_3_workflow.png")
    print(FIGURES_DIR / "figure_4_9_model_performance_comparison.png")


if __name__ == "__main__":
    main()