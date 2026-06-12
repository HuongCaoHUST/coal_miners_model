import argparse
from pathlib import Path

from .config import DEFAULT_CLASSES, MODEL_PRESETS, TrainConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a multi-label PPE classifier.")
    parser.add_argument("--data-root", type=Path, help="Directory containing train/valid/test folders.")
    parser.add_argument("--train-dir", type=Path, help="Training image directory.")
    parser.add_argument("--valid-dir", type=Path, help="Validation image directory.")
    parser.add_argument("--test-dir", type=Path, help="Test image directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_PRESETS),
        default="efficientnet_lite0",
        help="Model preset to train.",
    )
    parser.add_argument(
        "--model-name",
        help="Custom timm model name. Overrides --model when provided.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--test-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--focal-alpha", type=float, default=0.5)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--threshold-min", type=float, default=0.3)
    parser.add_argument("--threshold-max", type=float, default=0.8)
    parser.add_argument("--threshold-step", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained ImageNet weights.")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--quantize", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainConfig:
    if args.data_root:
        train_dir = args.train_dir or args.data_root / "train"
        valid_dir = args.valid_dir or args.data_root / "valid"
        test_dir = args.test_dir or args.data_root / "test"
    else:
        missing = [
            name
            for name, value in {
                "--train-dir": args.train_dir,
                "--valid-dir": args.valid_dir,
                "--test-dir": args.test_dir,
            }.items()
            if value is None
        ]
        if missing:
            raise SystemExit(
                "Provide --data-root or all explicit split directories: " + ", ".join(missing)
            )
        train_dir = args.train_dir
        valid_dir = args.valid_dir
        test_dir = args.test_dir

    model_name = args.model_name or MODEL_PRESETS[args.model]

    return TrainConfig(
        train_dir=train_dir,
        valid_dir=valid_dir,
        test_dir=test_dir,
        output_dir=args.output_dir,
        classes=tuple(args.classes),
        model_name=model_name,
        image_size=args.image_size,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_step=args.threshold_step,
        pretrained=not args.no_pretrained,
        export_onnx=args.export_onnx,
        quantize=args.quantize,
        visualize=args.visualize,
        seed=args.seed,
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)
    from .training import train

    train(config)
