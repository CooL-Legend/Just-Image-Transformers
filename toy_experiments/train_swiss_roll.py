"""Train the paired toy diffusion models on Swiss rolls at fixed D=512."""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import PROJECT_ROOT, experiment_preset, validate_config
from .sweep import run_sweep


AMBIENT_DIMENSION = 512
DEFAULT_INTRINSIC_DIMENSIONS = (2, 4, 8, 16)


def main(argv=None):
    # Match the executable D=512 training cell in ah-eperiment1.ipynb.
    defaults = replace(
        experiment_preset("quick_spiral"),
        dimensions=(AMBIENT_DIMENSION,),
        distribution="swiss_roll",
        steps=1000,
        batch_size=16,
        num_points=4096,
        log_every=50,
        noise_std=0.0,
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--d", type=int, nargs="+", default=DEFAULT_INTRINSIC_DIMENSIONS, metavar="d",
                        help="Intrinsic dimensions to sweep")

    training = parser.add_argument_group("Training")
    training.add_argument("--steps", type=int, default=defaults.steps, help="Optimizer updates per model")
    training.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Batch items per update")
    training.add_argument("--num-points", type=int, default=defaults.num_points, help="Points per batch item")
    training.add_argument("--seeds", type=int, nargs="+", default=defaults.seeds, help="Training seeds")
    training.add_argument("--log-every", type=int, default=defaults.log_every, help="Updates between loss logs")
    training.add_argument("--checkpoint-every", type=int, default=defaults.checkpoint_every,
                          help="Updates between checkpoints")
    training.add_argument("--sampling-steps", type=int, default=defaults.sampling_steps,
                          help="Integration steps for generated samples")
    training.add_argument("--device", default=defaults.device, help="Training device")
    training.add_argument("--output-dir", type=Path,
                          help="Results root. Defaults to results/ah_experiment2_D512_steps<steps>.")

    geometry = parser.add_argument_group("Swiss-roll geometry")
    geometry.add_argument("--turns", type=float, default=defaults.turns, help="Number of spiral turns")
    geometry.add_argument("--start-angle", type=float, default=defaults.swiss_roll_start_angle,
                          help="Starting angle in radians")
    geometry.add_argument("--inner-radius", type=float, default=defaults.swiss_roll_inner_radius,
                          help="Radius at the start of the roll")
    geometry.add_argument("--radial-growth-per-turn", type=float, default=defaults.swiss_roll_radial_growth_per_turn,
                          help="Radial increase per full turn")
    geometry.add_argument("--flat-range", type=float, nargs=2, default=defaults.swiss_roll_flat_range,
                          metavar=("LOW", "HIGH"), help="Uniform range for each flat coordinate")
    geometry.add_argument("--noise-std", type=float, default=defaults.noise_std,
                          help="Gaussian noise in each feature coordinate before embedding")

    args = parser.parse_args(argv)
    if len(set(args.d)) != len(args.d):
        parser.error("Provide each intrinsic dimension only once.")
    output_root = args.output_dir or PROJECT_ROOT / "results" / f"ah_experiment2_D512_steps{args.steps}"
    base = replace(
        defaults, steps=args.steps, batch_size=args.batch_size, num_points=args.num_points,
        seeds=tuple(args.seeds), log_every=args.log_every, checkpoint_every=args.checkpoint_every,
        sampling_steps=args.sampling_steps, device=args.device, turns=args.turns, noise_std=args.noise_std,
        swiss_roll_start_angle=args.start_angle, swiss_roll_inner_radius=args.inner_radius,
        swiss_roll_radial_growth_per_turn=args.radial_growth_per_turn,
        swiss_roll_flat_range=tuple(args.flat_range),
    )
    configs = [
        replace(base, intrinsic_dim=d, output_dir=str(output_root / f"d_{d}"))
        for d in args.d
    ]
    for config in configs:
        try:
            validate_config(config)
        except (ValueError, RuntimeError) as exc:
            parser.error(f"d={config.intrinsic_dim}: {exc}")

    quality_tables = []
    exit_code = 0
    for config in configs:
        d = config.intrinsic_dim
        print(f"\nSwiss roll: d={d}, D={AMBIENT_DIMENSION}, {config.steps} updates per model", flush=True)
        output = run_sweep(config)
        quality = output["quality"]
        quality.insert(0, "d", d)
        quality_tables.append(quality)
        complete = output["coverage"]["status"].eq("complete").all()
        del output
        if not complete:
            exit_code = 130
            break

    summary_path = output_root / "sweep_quality.csv"
    with TemporaryDirectory(dir=output_root) as temp_dir:
        temp_path = Path(temp_dir) / summary_path.name
        pd.concat(quality_tables, ignore_index=True).to_csv(temp_path, index=False)
        temp_path.replace(summary_path)
    print(f"Sweep quality saved to {summary_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
