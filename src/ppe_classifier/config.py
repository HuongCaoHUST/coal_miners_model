from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_CLASSES = ("Helmet", "Lamp", "Mask", "Shoes", "Suit")
MODEL_PRESETS = {
    "resnet18": "resnet18",
    "mobilenetv3_small": "mobilenetv3_small_100",
    "densenet121": "densenet121",
    "efficientnet_lite0": "efficientnet_lite0",
    "vit_tiny": "vit_tiny_patch16_224",
}


@dataclass(frozen=True)
class TrainConfig:
    train_dir: Path
    valid_dir: Path
    test_dir: Path
    output_dir: Path = Path("outputs")
    classes: tuple[str, ...] = field(default_factory=lambda: DEFAULT_CLASSES)
    model_name: str = MODEL_PRESETS["efficientnet_lite0"]
    image_size: int = 224
    batch_size: int = 64
    test_batch_size: int = 16
    num_workers: int = 2
    epochs: int = 50
    patience: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    focal_alpha: float = 0.5
    focal_gamma: float = 2.0
    threshold_min: float = 0.3
    threshold_max: float = 0.8
    threshold_step: float = 0.02
    pretrained: bool = True
    export_onnx: bool = False
    quantize: bool = False
    visualize: bool = False
    seed: int = 42

    @property
    def train_csv(self) -> Path:
        return self.train_dir / "_classes.csv"

    @property
    def valid_csv(self) -> Path:
        return self.valid_dir / "_classes.csv"

    @property
    def test_csv(self) -> Path:
        return self.test_dir / "_classes.csv"

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def model_slug(self) -> str:
        return "".join(
            character if character.isalnum() else "_"
            for character in self.model_name.lower()
        ).strip("_")
