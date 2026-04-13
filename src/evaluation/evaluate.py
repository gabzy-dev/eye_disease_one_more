import torch
from sklearn.metrics import confusion_matrix, roc_auc_score
import numpy as np

from src.evaluation.metrics import compute_classification_metrics


def evaluate_model(model, dataloader, device, num_classes: int):
    model.eval()
    y_true, y_pred = [], []
    y_probs = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())

    metrics = compute_classification_metrics(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    try:
        y_true_onehot = np.eye(num_classes)[y_true]
        auc = roc_auc_score(y_true_onehot, np.array(y_probs), multi_class="ovr")
    except Exception:
        auc = None

    metrics["auroc"] = auc
    return metrics, cm, y_true, y_pred