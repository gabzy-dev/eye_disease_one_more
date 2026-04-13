# Eye Diseases Classification Dissertation Project

This repository contains the implementation for an academic deep learning project on automated eye disease classification from retinal/fundus images. The project compares a custom convolutional neural network against transfer-learning models for four image classes:

- `cataract`
- `diabetic_retinopathy`
- `glaucoma`
- `normal`

The implementation covers dataset inspection, train/validation/test splitting, image augmentation, model training, evaluation, and generation of dissertation-ready figures.

## Project Structure

```text
.
|-- config.yaml                         # Main experiment configuration
|-- run.py                              # End-to-end training/evaluation entry point
|-- requirements.txt                    # Python package requirements
|-- data/
|   |-- raw/eyes_disease/dataset/       # Original class-organized image dataset
|   |-- processed/                      # Train/val/test ImageFolder dataset
|   |-- interim/sampled_preview/        # Sample images copied during inspection
|   `-- metadata/                       # Dataset inspection and split summaries
|-- notebooks/                          # Dissertation exploration notebooks
|-- outputs/
|   |-- models/                         # Saved best model checkpoints
|   |-- results/                        # Metrics and confusion matrix CSV files
|   `-- figures/                        # Training curves and report figures
`-- src/
    |-- config/                         # Configuration loading
    |-- data/                           # Dataset inspection, splitting, dataloaders
    |-- evaluation/                     # Metrics and test-set evaluation
    |-- models/                         # CNN and transfer-learning model definitions
    |-- reports/                        # Figure generation scripts
    |-- training/                       # Training loop
    `-- utils/                          # Plotting and reproducibility helpers
```

## Dataset

The raw dataset is expected at:

```text
data/raw/eyes_disease/dataset/
```

It should follow the PyTorch `ImageFolder` layout:

```text
dataset/
|-- cataract/
|-- diabetic_retinopathy/
|-- glaucoma/
`-- normal/
```

The current metadata records 4,217 valid images:

| Class | Images | Percentage |
| --- | ---: | ---: |
| cataract | 1,038 | 24.61% |
| diabetic_retinopathy | 1,098 | 26.04% |
| glaucoma | 1,007 | 23.88% |
| normal | 1,074 | 25.47% |

The implemented split is 70% training, 15% validation, and 15% testing with seed `42`.

## Models

The project evaluates five models:

| Model | Implementation |
| --- | --- |
| Custom CNN | Three convolutional blocks followed by a dense classifier |
| VGG16 | Torchvision pretrained VGG16 with frozen feature extractor and replaced final classifier layer |
| ResNet50 | Torchvision pretrained ResNet50 with frozen backbone and replaced `fc` layer |
| EfficientNet-B0 | Torchvision pretrained EfficientNet-B0 with frozen backbone and replaced classifier layer |
| DenseNet121 | Torchvision pretrained DenseNet121 with frozen backbone and replaced classifier layer |

Images are resized to `224 x 224`. Training uses random horizontal flipping, random rotation, color jitter, tensor conversion, and ImageNet normalization. Validation and testing use resizing, tensor conversion, and ImageNet normalization only.

## Training Configuration

The default experiment settings are defined in `config.yaml`:

| Setting | Value |
| --- | --- |
| Seed | 42 |
| Image size | 224 |
| Batch size | 32 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Weight decay | 0.00001 |
| Loss | Cross entropy |
| Early stopping patience | 3 epochs |

If a checkpoint already exists in `outputs/models/`, `run.py` loads it and evaluates the model instead of retraining it.

## Setup

Create and activate a Python environment, then install the required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The transfer-learning models use torchvision pretrained weights. The first run may need internet access to download those weights if they are not already cached.

## Reproducing the Pipeline

Inspect the raw dataset and export metadata:

```bash
python -m src.data.inspect_dataset
```

Create the train/validation/test split:

```bash
python -m src.data.split_dataset
```

Train or evaluate all configured models:

```bash
python run.py
```

Generate dissertation figures for dataset distribution, sample images, workflow, and model comparison:

```bash
python -m src.reports.export_figures
```

Generate confusion matrix figures:

```bash
python -m src.reports.generate_confusion_matrix_figures
```

## Current Results

The saved test-set metrics in `outputs/results/metrics_summary.csv` are:

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| custom_cnn | 0.8110 | 0.8091 | 0.8070 | 0.8054 | N/A |
| vgg16 | 0.8866 | 0.8905 | 0.8841 | 0.8842 | 0.9807 |
| resnet50 | 0.7969 | 0.8018 | 0.7949 | 0.7959 | 0.9473 |
| efficientnet | 0.8079 | 0.8134 | 0.8078 | 0.8085 | 0.9513 |
| densenet121 | 0.8031 | 0.8247 | 0.8016 | 0.8010 | 0.9539 |

Based on the saved metrics, VGG16 has the highest accuracy and macro F1-score among the evaluated models.

## Outputs

Important generated files include:

- `data/metadata/class_distribution.csv`
- `data/metadata/image_summary.csv`
- `data/metadata/bad_images.csv`
- `data/metadata/split_summary.csv`
- `outputs/models/*_best.pth`
- `outputs/results/metrics_summary.csv`
- `outputs/results/confusion_matrix_*.csv`
- `outputs/figures/*_training_curve.png`
- `outputs/figures/figure_4_1_class_distribution.png`
- `outputs/figures/figure_4_2_sample_images.png`
- `outputs/figures/figure_4_3_workflow.png`
- `outputs/figures/figure_4_9_model_performance_comparison.png`
- `outputs/figures/figure_4_10_confusion_matrix_custom_cnn.png`
- `outputs/figures/figure_4_11_confusion_matrix_vgg16.png`
- `outputs/figures/figure_4_12_confusion_matrix_resnet50.png`
- `outputs/figures/figure_4_13_confusion_matrix_efficientnet.png`
- `outputs/figures/figure_4_14_confusion_matrix_densenet121.png`

## Notebooks

The `notebooks/` directory contains supporting academic analysis:

- `01_dataset_inspection.ipynb`
- `02_preprocessing_preview.ipynb`
- `03_training_experiments.ipynb`
- `04_results_analysis.ipynb`

## Notes

This project is intended for academic experimentation and dissertation reporting. It is not a clinical diagnostic tool and should not be used for medical decision-making without appropriate validation, regulatory review, and expert oversight.
