"""
Generate samples from a trained JiT checkpoint. All knobs live in config.py
(`ckpt_path`, `sample_n`, `sample_classes`, `sample_out`, `sample_seed`,
`cfg_scale`, `num_sampling_steps`). Run:

    python -m jit.sample
"""
import math
from pathlib import Path

import torch
from torchvision.utils import save_image

from .config import ACTIVE as cfg
from .data import denormalize
from .diffusion import euler_sample
from .model import JiT
from .runtime import get_device


def main():
    torch.manual_seed(cfg.sample_seed)

    device = torch.device(get_device())
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    # Architecture must match the trained model — read from the checkpoint's saved cfg.
    ckpt = torch.load(cfg.ckpt_path, map_location=device)
    cfg_dict = ckpt["cfg"]

    model = JiT(
        image_size=cfg_dict["image_size"],
        patch_size=cfg_dict["patch_size"],
        in_channels=cfg_dict["in_channels"],
        hidden_dim=cfg_dict["hidden_dim"],
        depth=cfg_dict["depth"],
        num_heads=cfg_dict["num_heads"],
        mlp_ratio=cfg_dict["mlp_ratio"],
        bottleneck_dim=cfg_dict["bottleneck_dim"],
        num_classes=cfg_dict["num_classes"],
        class_dropout=cfg_dict["class_dropout"],
    ).to(device)
    # Use EMA weights for sampling — they generally give better FID.
    model.load_state_dict(ckpt["ema"])
    model.eval()

    if cfg.sample_classes is None:
        n = cfg.sample_n
        y = torch.arange(n, device=device) % cfg_dict["num_classes"]
    else:
        y = torch.tensor(cfg.sample_classes, device=device, dtype=torch.long)
        n = y.numel()

    with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
        samples = euler_sample(
            model,
            shape=(n, cfg_dict["in_channels"], cfg_dict["image_size"], cfg_dict["image_size"]),
            y=y,
            num_steps=cfg.num_sampling_steps,
            cfg_scale=cfg.cfg_scale,
            noise_scale=cfg_dict["noise_scale"],
            clip=cfg_dict["clip_one_minus_t"],
            device=device,
        )

    out_path = Path(cfg.sample_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(
        denormalize(samples.float()),
        out_path,
        nrow=int(math.ceil(math.sqrt(n))),
    )
    print(f"saved: {out_path}")

    if "classes" in ckpt:
        names = [ckpt["classes"][i] for i in y.tolist()]
        print("classes:", names)


if __name__ == "__main__":
    main()
