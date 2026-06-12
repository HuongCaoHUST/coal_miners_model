from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class SquarePad:
    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        max_wh = max(width, height)
        horizontal_padding = int((max_wh - width) / 2)
        vertical_padding = int((max_wh - height) / 2)
        padding = (
            horizontal_padding,
            vertical_padding,
            max_wh - width - horizontal_padding,
            max_wh - height - vertical_padding,
        )
        return TF.pad(image, padding, 0, "constant")


class PPEDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: Path,
        classes: tuple[str, ...],
        transform=None,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.classes = classes
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int):
        row = self.dataframe.iloc[index]
        image_path = self.image_dir / row["filename"]
        image = Image.open(image_path).convert("RGB")
        labels = torch.tensor(row[list(self.classes)].values.astype("float32"))

        if self.transform:
            image = self.transform(image)

        return image, labels


def build_train_transforms(image_size: int):
    return transforms.Compose(
        [
            SquarePad(),
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
            ),
            transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.2,
                hue=0.1,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        ]
    )


def build_eval_transforms(image_size: int):
    return transforms.Compose(
        [
            SquarePad(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def validate_dataframe(dataframe: pd.DataFrame, classes: tuple[str, ...], csv_path: Path) -> None:
    required_columns = {"filename", *classes}
    missing_columns = sorted(required_columns - set(dataframe.columns))
    if missing_columns:
        raise ValueError(f"{csv_path} is missing columns: {', '.join(missing_columns)}")


def load_dataloaders(config):
    train_df = pd.read_csv(config.train_csv)
    valid_df = pd.read_csv(config.valid_csv)
    test_df = pd.read_csv(config.test_csv)

    validate_dataframe(train_df, config.classes, config.train_csv)
    validate_dataframe(valid_df, config.classes, config.valid_csv)
    validate_dataframe(test_df, config.classes, config.test_csv)

    train_dataset = PPEDataset(
        train_df,
        config.train_dir,
        config.classes,
        build_train_transforms(config.image_size),
    )
    valid_dataset = PPEDataset(
        valid_df,
        config.valid_dir,
        config.classes,
        build_eval_transforms(config.image_size),
    )
    test_dataset = PPEDataset(
        test_df,
        config.test_dir,
        config.classes,
        build_eval_transforms(config.image_size),
    )

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
        ),
        "valid": DataLoader(
            valid_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=config.test_batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        ),
        "sizes": {
            "train": len(train_dataset),
            "valid": len(valid_dataset),
            "test": len(test_dataset),
        },
    }

