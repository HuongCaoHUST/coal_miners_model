import csv
import json
import random
from dataclasses import asdict

import numpy as np
import torch
import torch.optim as optim
from tqdm.auto import tqdm

from .data import load_dataloaders
from .export import export_onnx, quantize_model
from .losses import FocalLoss
from .metrics import evaluate_full_metrics, find_best_threshold
from .model import create_model
from .visualize import visualize_predictions


def create_run_dir(output_dir, model_slug: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / model_slug
    if not base.exists():
        base.mkdir()
        return base

    index = 2
    while True:
        run_dir = output_dir / f"{model_slug}{index}"
        if not run_dir.exists():
            run_dir.mkdir()
            return run_dir
        index += 1


def append_epoch_metrics(results_path, row: dict) -> None:
    write_header = not results_path.exists()
    with results_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_metrics(metrics: dict, classes: tuple[str, ...]) -> None:
    print(f"\nExact Match Accuracy: {metrics['exact_match_accuracy'] * 100:.2f}%")
    print(f"Hamming Loss: {metrics['hamming_loss']:.4f}")
    print("\nMacro Averages")
    print(
        f"Precision: {metrics['macro_precision']:.4f} | "
        f"Recall: {metrics['macro_recall']:.4f} | F1: {metrics['macro_f1']:.4f}"
    )
    print("\nMicro Averages")
    print(
        f"Precision: {metrics['micro_precision']:.4f} | "
        f"Recall: {metrics['micro_recall']:.4f} | F1: {metrics['micro_f1']:.4f}"
    )
    print("\nWeighted Averages")
    print(
        f"Precision: {metrics['weighted_precision']:.4f} | "
        f"Recall: {metrics['weighted_recall']:.4f} | F1: {metrics['weighted_f1']:.4f}"
    )
    print("\nPer-class metrics")
    for index, class_name in enumerate(classes):
        print(
            f"{class_name:8s} | "
            f"Prec: {metrics['per_class_precision'][index]:.4f} | "
            f"Recall: {metrics['per_class_recall'][index]:.4f} | "
            f"F1: {metrics['per_class_f1'][index]:.4f}"
        )
    print("\nDetailed Classification Report")
    print(metrics["classification_report"])


def train(config) -> dict:
    set_seed(config.seed)
    run_dir = create_run_dir(config.output_dir, config.model_slug)
    results_path = run_dir / "results.csv"
    print(f"Run dir: {run_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loaders = load_dataloaders(config)
    print(
        f"Train: {loaders['sizes']['train']} | "
        f"Valid: {loaders['sizes']['valid']} | Test: {loaders['sizes']['test']}"
    )

    print(f"Model: {config.model_name}")
    model = create_model(config.model_name, config.num_classes, config.pretrained).to(device)
    print(f"Parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")

    criterion = FocalLoss(alpha=config.focal_alpha, gamma=config.focal_gamma)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    total_steps = len(loaders["train"]) * config.epochs
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=1e-6,
    )

    best_model_path = run_dir / "weights_best.pth"
    last_model_path = run_dir / "weights_last.pth"
    best_val_f1 = -1.0
    best_threshold = 0.5
    early_stop_counter = 0

    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0

        progress = tqdm(loaders["train"], desc=f"Epoch {epoch + 1}/{config.epochs} [Train]")
        for images, labels in progress:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        avg_train_loss = train_loss / len(loaders["train"])

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in loaders["valid"]:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(loaders["valid"])
        threshold, val_f1 = find_best_threshold(
            model,
            loaders["valid"],
            device,
            config.threshold_min,
            config.threshold_max,
            config.threshold_step,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": float(avg_train_loss),
            "val_loss": float(avg_val_loss),
            "val_macro_f1": float(val_f1),
            "threshold": float(threshold),
            "lr": float(current_lr),
        }
        append_epoch_metrics(results_path, epoch_metrics)

        print(
            f"Epoch {epoch + 1}: Train Loss={avg_train_loss:.4f} | "
            f"Val Loss={avg_val_loss:.4f} | Val Macro F1={val_f1:.4f} "
            f"(threshold={threshold:.2f})"
        )

        torch.save(model.state_dict(), last_model_path)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_threshold = threshold
            torch.save(model.state_dict(), best_model_path)
            early_stop_counter = 0
            print(f"Saved best model: {best_model_path} (F1={best_val_f1:.4f})")
        else:
            early_stop_counter += 1
            if early_stop_counter >= config.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    print(
        f"\nTraining finished. Best Val Macro F1={best_val_f1:.4f} "
        f"with threshold={best_threshold:.2f}"
    )

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    print(f"\n========== TEST EVALUATION (threshold={best_threshold:.2f}) ==========")
    test_metrics = evaluate_full_metrics(
        model,
        loaders["test"],
        device,
        config.classes,
        threshold=best_threshold,
    )
    test_metrics["best_val_macro_f1"] = float(best_val_f1)
    print_metrics(test_metrics, config.classes)

    test_metrics["run_dir"] = str(run_dir)

    metrics_path = run_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(test_metrics, file, ensure_ascii=False, indent=2)
    print(f"Saved metrics: {metrics_path}")

    config_path = run_dir / "config.json"
    serializable_config = {
        key: str(value) if hasattr(value, "__fspath__") else value
        for key, value in asdict(config).items()
    }
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(serializable_config, file, ensure_ascii=False, indent=2)
    print(f"Saved config: {config_path}")

    if config.visualize:
        predictions_path = run_dir / "predictions.png"
        visualize_predictions(
            model,
            loaders["test"],
            device,
            config.classes,
            best_threshold,
            predictions_path,
        )
        print(f"Saved predictions: {predictions_path}")

    if config.quantize:
        quantized_path = run_dir / "weights_quantized.pth"
        quantize_model(model, loaders["train"], quantized_path)
        print(f"Saved quantized model: {quantized_path}")

    if config.export_onnx:
        onnx_path = run_dir / "model.onnx"
        export_onnx(model, onnx_path, config.image_size)
        print(f"Saved ONNX model: {onnx_path}")

    print("\nPipeline completed.")
    return test_metrics
