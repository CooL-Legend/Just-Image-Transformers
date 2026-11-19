"""Quality, loss history, coverage, and balanced multi-seed CSV exports."""

import os
from pathlib import Path

import pandas as pd

from .checkpoints import atomic_json, load_artifact
from .config import PRED_TYPES, quality_metric


def aggregate_quality(frame, metric="sliced_W1_2d"):
    columns = ["D", "prediction", "seed_count", f"{metric}_mean", f"{metric}_std",
               "off_plane_RMS_mean", "off_plane_RMS_std", "real_vs_real_W1_mean"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    return frame.groupby(["D", "prediction"], as_index=False).agg(**{
        "seed_count": ("seed", "nunique"), f"{metric}_mean": (metric, "mean"),
        f"{metric}_std": (metric, "std"), "off_plane_RMS_mean": ("off_plane_RMS", "mean"),
        "off_plane_RMS_std": ("off_plane_RMS", "std"),
        "real_vs_real_W1_mean": ("real_vs_real_W1", "mean")})

def export_reports(config, results):
    root = Path(config.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    quality_rows, group_rows, history_rows = [], {}, []
    for (seed, D, pred), record in sorted(results.items()):
        quality_rows.append(dict(seed=seed, D=D, prediction=pred, steps=record["step"], **record["metrics"]))
        group_rows[(seed, D)] = record["group"]
        for kind in ("train", "val"):
            for step, value in record["histories"][kind]:
                history_rows.append(dict(seed=seed, D=D, prediction=pred, kind=kind, step=step, loss=value))
    metric = quality_metric(config)
    quality = pd.DataFrame(quality_rows, columns=["seed", "D", "prediction", "steps", metric, "off_plane_RMS", "real_vs_real_W1"])
    groups = pd.DataFrame(list(group_rows.values()), columns=["seed", "D", "elapsed_seconds", "peak_gpu_mb",
        "mode", "compiled", "microbatch", "fused", "device"])
    coverage_rows = []
    for seed in config.seeds:
        for D in config.dimensions:
            checkpoint = None
            if not all((seed, D, p) in results for p in PRED_TYPES):
                checkpoint = load_artifact(config, D, seed, quiet=True)
            for pred in PRED_TYPES:
                complete = (seed, D, pred) in results
                step = config.steps if complete else (checkpoint["step"] if checkpoint else 0)
                coverage_rows.append(dict(seed=seed, D=D, prediction=pred, step=step,
                                          status="complete" if complete else "partial" if step else "pending"))
                if checkpoint:
                    for kind in ("train", "val"):
                        for history_step, value in checkpoint["histories"][pred][kind]:
                            history_rows.append(dict(seed=seed, D=D, prediction=pred, kind=kind,
                                                     step=history_step, loss=value))
    coverage = pd.DataFrame(coverage_rows)
    full_seeds = [seed for seed in config.seeds
                  if all((seed, D, p) in results for D in config.dimensions for p in PRED_TYPES)]
    summary = aggregate_quality(quality, metric)
    balanced_summary = aggregate_quality(quality[quality["seed"].isin(full_seeds)], metric)
    histories = pd.DataFrame(history_rows, columns=["seed", "D", "prediction", "kind", "step", "loss"])
    tables = dict(quality=quality, summary=summary, balanced_summary=balanced_summary,
                  groups=groups, coverage=coverage, histories=histories)
    for name, table in tables.items():
        temp = root / f"{name}.tmp.csv"
        table.to_csv(temp, index=False)
        os.replace(temp, root / f"{name}.csv")
    atomic_json(root / "coverage_summary.json", dict(complete_seeds=full_seeds,
                completed_jobs=len(results), requested_jobs=len(config.seeds) * len(config.dimensions) * 3))
    return tables
