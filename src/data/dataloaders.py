from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.data.augmentations import get_train_transforms, get_eval_transforms


def get_dataloaders(processed_dir: Path, image_size: int, batch_size: int, num_workers: int = 2):
    train_dataset = ImageFolder(processed_dir / "train", transform=get_train_transforms(image_size))
    val_dataset = ImageFolder(processed_dir / "val", transform=get_eval_transforms(image_size))
    test_dataset = ImageFolder(processed_dir / "test", transform=get_eval_transforms(image_size))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader