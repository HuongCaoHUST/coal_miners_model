from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def visualize_predictions(model, dataloader, device, classes, threshold, output_path: Path, num_samples=5):
    model.eval()
    images, labels = next(iter(dataloader))
    images = images.to(device)

    with torch.no_grad():
        outputs = model(images)
        probs = torch.sigmoid(outputs)
        predictions = (probs > threshold).int().cpu()

    sample_count = min(num_samples, images.shape[0])
    figure, axes = plt.subplots(1, sample_count, figsize=(4 * sample_count, 5))
    if sample_count == 1:
        axes = [axes]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    for index in range(sample_count):
        image = images[index].cpu().numpy().transpose(1, 2, 0)
        image = np.clip(std * image + mean, 0, 1)

        true_labels = [classes[j] for j in range(len(classes)) if labels[index][j] == 1]
        predicted_labels = [classes[j] for j in range(len(classes)) if predictions[index][j] == 1]
        color = "green" if set(true_labels) == set(predicted_labels) else "red"

        axes[index].imshow(image)
        axes[index].set_title(
            f"True: {', '.join(true_labels)}\nPred: {', '.join(predicted_labels)}",
            color=color,
            fontsize=10,
        )
        axes[index].axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

