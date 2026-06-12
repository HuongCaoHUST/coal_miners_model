import torch.nn as nn
import timm


def create_model(model_name: str, num_classes: int, pretrained: bool = True):
    model = timm.create_model(model_name, pretrained=pretrained)

    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return model

    if hasattr(model, "get_classifier") and hasattr(model, "reset_classifier"):
        model.reset_classifier(num_classes=num_classes)
        return model

    raise ValueError(f"Unsupported classifier head for model: {model_name}")

