"""
Small-sample dataset wrapper.

Expects an ImageFolder layout:
    data_root/
        class_a/
            img1.jpg
            img2.jpg
        class_b/
            ...
"""
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class SmallImageFolder(Dataset):
    def __init__(
        self,
        root: str,
        image_size: int = 256,
        num_classes_to_use: Optional[int] = None,
        max_per_class: Optional[int] = None,
        augment: bool = True,
    ):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"data_root does not exist: {self.root}")

        # Discover classes.
        class_dirs = sorted([p for p in self.root.iterdir() if p.is_dir()])
        if num_classes_to_use is not None:
            class_dirs = class_dirs[:num_classes_to_use]
        self.classes = [p.name for p in class_dirs]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        # Discover samples with optional per-class cap.
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        self.samples = []
        for cdir in class_dirs:
            paths = sorted([p for p in cdir.rglob("*") if p.suffix.lower() in exts])
            if max_per_class is not None:
                paths = paths[:max_per_class]
            cls = self.class_to_idx[cdir.name]
            self.samples.extend((str(p), cls) for p in paths)

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under {self.root}")

        tfs = [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
        ]
        if augment:
            tfs.append(transforms.RandomHorizontalFlip())
        tfs += [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # -> [-1, 1]
        ]
        self.transform = transforms.Compose(tfs)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, cls = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), cls


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Map [-1, 1] -> [0, 1], clamped."""
    return (x * 0.5 + 0.5).clamp(0.0, 1.0)