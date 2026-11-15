"""
Quick EDA for JIT/imagenet-10/: per-class image counts, raw H x W x C, and a
2x5 grid of 10 random samples per class.

Run from the project root:
    python JIT/inspect_data.py
"""
from collections import Counter
from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image

# Same set as JIT/data.py:41, applied case-insensitively.
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SAMPLES_PER_CLASS = 10
GRID_ROWS, GRID_COLS = 2, 5
SEED = 0

# PIL mode -> channel count.
MODE_CHANNELS = {"1": 1, "L": 1, "P": 1, "RGB": 3, "RGBA": 4, "CMYK": 4, "I": 1, "F": 1}


def channels_for(mode: str) -> int:
    return MODE_CHANNELS.get(mode, len(mode))


def main() -> None:
    here = Path(__file__).resolve().parent
    data_root = here / "imagenet-10"
    out_dir = here / "eda_outputs"
    out_dir.mkdir(exist_ok=True)

    rng = random.Random(SEED)

    class_dirs = sorted(p for p in data_root.iterdir() if p.is_dir())
    print(f"Found {len(class_dirs)} classes under {data_root}\n")

    for cdir in class_dirs:
        paths = sorted(p for p in cdir.rglob("*") if p.suffix.lower() in EXTS)
        n = len(paths)

        dim_counter: Counter = Counter()
        for p in paths:
            with Image.open(p) as img:
                w, h = img.size
                c = channels_for(img.mode)
            dim_counter[(h, w, c)] += 1

        unique_dims = len(dim_counter)
        most_common_dim, most_common_n = dim_counter.most_common(1)[0]

        print(f"=== {cdir.name} ===")
        print(f"  images: {n}")
        print(f"  unique (H, W, C): {unique_dims}")
        print(
            f"  most common: {most_common_dim[0]} x {most_common_dim[1]} x "
            f"{most_common_dim[2]}  ({most_common_n}/{n})"
        )
        if unique_dims > 1:
            top = dim_counter.most_common(5)
            preview = ", ".join(f"{h}x{w}x{c}:{k}" for (h, w, c), k in top)
            print(f"  top dims: {preview}")
        print()

        sample_paths = rng.sample(paths, min(SAMPLES_PER_CLASS, n))

        fig, axes = plt.subplots(
            GRID_ROWS, GRID_COLS, figsize=(GRID_COLS * 2.4, GRID_ROWS * 2.6)
        )
        fig.suptitle(f"{cdir.name}  (n={n})")
        for ax, p in zip(axes.flat, sample_paths):
            with Image.open(p) as img:
                w, h = img.size
                c = channels_for(img.mode)
                ax.imshow(img)
            ax.set_title(f"{h}x{w}x{c}", fontsize=8)
            ax.axis("off")
        for ax in list(axes.flat)[len(sample_paths):]:
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(out_dir / f"{cdir.name}.png", dpi=120)

    plt.show()


if __name__ == "__main__":
    main()
