"""
JiT training script. All knobs live in config.py — edit `ACTIVE` (and any
fields on the active preset) and run:
    python -m jit.train
"""
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from .config import ACTIVE as cfg
from .data import SmallImageFolder, denormalize
from .diffusion import EMA, euler_sample, training_loss
from .model import JiT, count_params
from .runtime import get_device


def get_lr(step: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    return base_lr


def main():
    out_dir = Path(cfg.out_dir)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    device = torch.device(get_device())
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    # --- data ---
    ds = SmallImageFolder(
        cfg.data_root,
        image_size=cfg.image_size,
        num_classes_to_use=cfg.num_classes_to_use,
        max_per_class=cfg.max_per_class,
    )
    cfg.num_classes = ds.num_classes
    print(f"[data] {len(ds)} images, {ds.num_classes} classes")

    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )

    # --- model ---
    model = JiT(
        image_size=cfg.image_size,
        patch_size=cfg.patch_size,
        in_channels=cfg.in_channels,
        hidden_dim=cfg.hidden_dim,
        depth=cfg.depth,
        num_heads=cfg.num_heads,
        mlp_ratio=cfg.mlp_ratio,
        bottleneck_dim=cfg.bottleneck_dim,
        num_classes=cfg.num_classes,
        class_dropout=cfg.class_dropout,
    ).to(device)
    print(f"[model] {count_params(model)/1e6:.2f}M params")

    if cfg.compile:
        model = torch.compile(model)

    ema = EMA(model, decay=cfg.ema_decay)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=cfg.betas,
        weight_decay=cfg.weight_decay,
    )

    # --- resume ---
    start_epoch = 0
    global_step = 0
    if cfg.resume_from:
        ckpt = torch.load(cfg.resume_from, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["step"]
        print(f"[resume] loaded from {cfg.resume_from}, epoch {start_epoch}")

    warmup_steps = cfg.warmup_epochs * max(1, len(loader))

    # --- train ---
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.time()
        running = 0.0

        for it, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            lr = get_lr(global_step, warmup_steps, cfg.lr)
            for g in opt.param_groups:
                g["lr"] = lr

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                loss = training_loss(
                    model, x, y,
                    mu=cfg.time_mu,
                    sigma=cfg.time_sigma,
                    noise_scale=cfg.noise_scale,
                    clip=cfg.clip_one_minus_t,
                )
            loss.backward()
            if cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            ema.update(model)

            running += loss.item()
            global_step += 1

            if global_step % cfg.log_every == 0:
                avg = running / cfg.log_every
                running = 0.0
                print(f"ep {epoch:4d}  step {global_step:7d}  lr {lr:.2e}  loss {avg:.4f}")

        # --- periodic sampling with EMA weights ---
        if (epoch + 1) % cfg.sample_every_epochs == 0 or epoch == cfg.epochs - 1:
            sample_model = JiT(
                image_size=cfg.image_size, patch_size=cfg.patch_size,
                in_channels=cfg.in_channels, hidden_dim=cfg.hidden_dim,
                depth=cfg.depth, num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio,
                bottleneck_dim=cfg.bottleneck_dim, num_classes=cfg.num_classes,
                class_dropout=cfg.class_dropout,
            ).to(device)
            ema.copy_to(sample_model)

            n = cfg.num_classes
            y_sample = torch.arange(n, device=device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
                samples = euler_sample(
                    sample_model,
                    shape=(n, cfg.in_channels, cfg.image_size, cfg.image_size),
                    y=y_sample,
                    num_steps=cfg.num_sampling_steps,
                    cfg_scale=cfg.cfg_scale,
                    noise_scale=cfg.noise_scale,
                    clip=cfg.clip_one_minus_t,
                    device=device,
                )
            save_image(
                denormalize(samples.float()),
                out_dir / "samples" / f"epoch_{epoch+1:04d}.png",
                nrow=int(math.ceil(math.sqrt(n))),
            )
            del sample_model

        # --- checkpoint ---
        if (epoch + 1) % cfg.ckpt_every_epochs == 0 or epoch == cfg.epochs - 1:
            torch.save({
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "epoch": epoch,
                "step": global_step,
                "cfg": cfg.__dict__,
                "classes": ds.classes,
            }, out_dir / "checkpoints" / f"epoch_{epoch+1:04d}.pt")

        print(f"[epoch {epoch+1}] done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
