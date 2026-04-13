from pathlib import Path
import csv
import torch

from src.config.settings import load_config
from src.utils.seed import set_seed
from src.utils.plotting import plot_training_history
from src.data.dataloaders import get_dataloaders
from src.training.trainer import train_model
from src.evaluation.evaluate import evaluate_model

from src.models.custom_cnn import CustomCNN
from src.models.vgg16_model import get_vgg16
from src.models.resnet50_model import get_resnet50
from src.models.efficientnet_model import get_efficientnet
from src.models.densenet121_model import get_densenet121


def get_model(model_name: str, num_classes: int):
    if model_name == "custom_cnn":
        return CustomCNN(num_classes)
    if model_name == "vgg16":
        return get_vgg16(num_classes)
    if model_name == "resnet50":
        return get_resnet50(num_classes)
    if model_name == "efficientnet":
        return get_efficientnet(num_classes)
    if model_name == "densenet121":
        return get_densenet121(num_classes)
    raise ValueError(f"Unknown model: {model_name}")


def main():
    config = load_config()
    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for p in config["paths"].values():
        if isinstance(p, Path):
            p.mkdir(parents=True, exist_ok=True)

    (
        train_dataset,
        val_dataset,
        test_dataset,
        train_loader,
        val_loader,
        test_loader,
    ) = get_dataloaders(
        processed_dir=config["paths"]["processed_data_dir"],
        image_size=config["dataset"]["image_size"],
        batch_size=config["dataset"]["batch_size"],
        num_workers=config["dataset"]["num_workers"],
    )

    num_classes = len(train_dataset.classes)
    model_names = config["models"]["names"]

    metrics_summary = []

    for model_name in model_names:
        model_save_path = config["paths"]["models_dir"] / f"{model_name}_best.pth"

        if model_save_path.exists():
            print(
                f"\n=== Loading existing {model_name}: "
                "best model already exists ==="
            )
            model = get_model(model_name, num_classes).to(device)
            model.load_state_dict(torch.load(model_save_path, map_location=device))

            metrics, cm, y_true, y_pred = evaluate_model(
                model, test_loader, device, num_classes
            )

            cm_path = config["paths"]["results_dir"] / f"confusion_matrix_{model_name}.csv"
            with open(cm_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerows(cm.tolist())

            row = {
                "model": model_name,
                **metrics,
            }
            metrics_summary.append(row)
            continue

        print(f"\n=== Training {model_name} ===")
        model = get_model(model_name, num_classes).to(device)

        model_save_path = config["paths"]["models_dir"] / f"{model_name}_best.pth"
        model, history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=config["training"]["epochs"],
            learning_rate=config["training"]["learning_rate"],
            weight_decay=config["training"]["weight_decay"],
            model_save_path=model_save_path,
            patience=config["training"]["early_stopping_patience"],
        )

        plot_training_history(
            history,
            title=f"{model_name} Training Curve",
            output_path=config["paths"]["figures_dir"] / f"{model_name}_training_curve.png",
        )

        metrics, cm, y_true, y_pred = evaluate_model(
            model, test_loader, device, num_classes
        )

        # save confusion matrix
        cm_path = config["paths"]["results_dir"] / f"confusion_matrix_{model_name}.csv"
        with open(cm_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(cm.tolist())

        row = {
            "model": model_name,
            **metrics,
        }
        metrics_summary.append(row)

    # save metrics summary
    summary_path = config["paths"]["results_dir"] / "metrics_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "auroc",
            ],
        )
        writer.writeheader()
        writer.writerows(metrics_summary)

    print(f"\nSaved metrics summary to: {summary_path}")


if __name__ == "__main__":
    main()
