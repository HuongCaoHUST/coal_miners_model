import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from tqdm.auto import tqdm


def collect_probabilities(model, dataloader, device, desc: str):
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=desc):
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())

    return np.concatenate(all_probs), np.concatenate(all_labels)


def find_best_threshold(model, dataloader, device, threshold_min, threshold_max, threshold_step):
    all_probs, all_labels = collect_probabilities(model, dataloader, device, "Finding threshold")

    best_threshold = 0.5
    best_f1 = 0.0

    for threshold in np.arange(threshold_min, threshold_max, threshold_step):
        predictions = (all_probs >= threshold).astype(int)
        f1 = f1_score(all_labels, predictions, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, best_f1


def evaluate_full_metrics(model, dataloader, device, classes, threshold=0.5):
    all_probs, all_labels = collect_probabilities(model, dataloader, device, "Evaluating")
    all_predictions = (all_probs >= threshold).astype(int)

    exact_accuracy = accuracy_score(all_labels, all_predictions)

    return {
        "threshold": float(threshold),
        "exact_match_accuracy": float(exact_accuracy),
        "subset_accuracy": float(exact_accuracy),
        "hamming_loss": float(hamming_loss(all_labels, all_predictions)),
        "macro_precision": float(
            precision_score(all_labels, all_predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(all_labels, all_predictions, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(all_labels, all_predictions, average="macro", zero_division=0)),
        "micro_precision": float(
            precision_score(all_labels, all_predictions, average="micro", zero_division=0)
        ),
        "micro_recall": float(
            recall_score(all_labels, all_predictions, average="micro", zero_division=0)
        ),
        "micro_f1": float(f1_score(all_labels, all_predictions, average="micro", zero_division=0)),
        "weighted_precision": float(
            precision_score(all_labels, all_predictions, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(all_labels, all_predictions, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(all_labels, all_predictions, average="weighted", zero_division=0)
        ),
        "per_class_precision": precision_score(
            all_labels,
            all_predictions,
            average=None,
            zero_division=0,
        ).tolist(),
        "per_class_recall": recall_score(
            all_labels,
            all_predictions,
            average=None,
            zero_division=0,
        ).tolist(),
        "per_class_f1": f1_score(
            all_labels,
            all_predictions,
            average=None,
            zero_division=0,
        ).tolist(),
        "classification_report": classification_report(
            all_labels,
            all_predictions,
            target_names=classes,
            zero_division=0,
        ),
    }

