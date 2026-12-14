"""Read one binary detection split from a tensor archive or class folders."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import ToTensor


def read_rgb(path):
    from torchvision.datasets.folder import pil_loader

    image = pil_loader(path)
    if image.size != (32, 32):
        raise ValueError(f"{path}: expected 32x32 pixels, got {image.size}")
    return image


def tensor_dataset(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    x, y = data["images"], data["labels"]
    if x.dtype != torch.float32 or x.ndim != 4 or x.shape[1:] != (3, 32, 32):
        raise ValueError(f"{path}: images must be float32 [N,3,32,32]")
    if y.shape != (len(x),) or y.dtype != torch.long or set(y.tolist()) != {0, 1}:
        raise ValueError(f"{path}: expected int64 labels [N] containing both 0 and 1")
    for chunk in x.split(1024):
        lo, hi = torch.aminmax(chunk)
        if not (lo >= 0 and hi <= 1):
            raise ValueError(f"{path}: expected finite pixels in [0,1]")
    return TensorDataset(x, y)


def loader(root, batch, shuffle=False):
    root = Path(root)
    archive = root / "samples.pt"
    if archive.is_file():
        if any(p.is_dir() for p in root.iterdir()):
            raise ValueError(f"{root}: use either samples.pt or class folders")
        dataset = tensor_dataset(archive)
    else:
        dataset = ImageFolder(root, loader=read_rgb, transform=ToTensor())
        if dataset.class_to_idx != {"0_normal": 0, "1_adversarial": 1}:
            raise ValueError(f"{root} requires exactly 0_normal and 1_adversarial")
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle)
