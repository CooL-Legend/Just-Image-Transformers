"""Run or resume a named dimension and seed sweep on a local or CUDA/MPS device."""

import time
from pathlib import Path

import torch

from .calibration import benchmark_sweep
from .checkpoints import (
    atomic_json,
    load_artifact,
    load_milestone_results,
    load_results,
    prepare_output,
    save_artifact,
    save_milestone_artifact,
)
from .config import apply_config, hardware_info
from .grouped import GroupTrainer, finish_group
from .reporting import export_reports
from .runtime import release_memory, synchronize


def next_memory_plan(plan):
    updated = dict(plan)
    if updated["compiled"]:
        updated["compiled"] = False
    elif updated["microbatch"] > 1:
        updated["microbatch"] = max(1, updated["microbatch"] // 2)
    elif updated["mode"] == "vectorized":
        updated["mode"] = "sequential"
    else:
        raise RuntimeError("Sequential FP32 at microbatch 1 still exceeds GPU memory. Resume on a larger GPU.")
    return updated


def _group_metadata(config, seed, D, trainer, active_plan):
    return dict(
        seed=seed,
        D=D,
        elapsed_seconds=trainer.elapsed_seconds,
        train_elapsed_seconds=trainer.train_elapsed_seconds,
        peak_gpu_mb=trainer.peak_gpu_mb,
        mode=active_plan["mode"],
        compiled=active_plan["compiled"],
        microbatch=active_plan["microbatch"],
        fused=active_plan["fused"],
        device=hardware_info(config).get("gpu", config.device),
    )


def run_group(config, D, seed, plan):
    checkpoint = load_artifact(config, D, seed)
    active_plan = dict(plan)
    if checkpoint and checkpoint["hardware"] == hardware_info(config):
        previous = checkpoint["plan"]
        active_plan["microbatch"] = min(active_plan["microbatch"], previous["microbatch"])
        if previous["mode"] == "sequential":
            active_plan["mode"] = "sequential"
        active_plan["compiled"] = active_plan["compiled"] and previous["compiled"]
        active_plan["seconds_per_step"] = max(active_plan["seconds_per_step"], previous.get("seconds_per_step", 0))
    if config.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(config.device)
    trainer = GroupTrainer(config, D, seed, active_plan)
    if checkpoint:
        trainer.restore(checkpoint)
    prior_seconds = trainer.elapsed_seconds
    prior_train_seconds = trainer.train_elapsed_seconds
    non_train_delta = 0.0
    start = time.monotonic()
    updating = False
    milestone_set = set(config.milestone_steps)

    def update_timing(*, include_train: bool = True):
        wall_delta = time.monotonic() - start
        trainer.elapsed_seconds = prior_seconds + wall_delta
        if include_train and prior_train_seconds is not None:
            trainer.train_elapsed_seconds = max(0.0, prior_train_seconds + wall_delta - non_train_delta)

    def save_progress(*, include_train: bool = True):
        update_timing(include_train=include_train)
        payload = trainer.checkpoint()
        save_artifact(config, payload)
        return payload

    def save_milestone_if_needed(ckpt_payload):
        if trainer.step not in milestone_set:
            return
        save_milestone_artifact(config, ckpt_payload, trainer.step, kind="checkpoint")
        if config.evaluate_milestones and trainer.step < config.steps:
            milestone_payload = finish_group(trainer)
            update_timing()
            milestone_payload["group"] = _group_metadata(config, seed, D, trainer, active_plan)
            save_milestone_artifact(config, milestone_payload, trainer.step, kind="result")

    print(
        f"seed={seed}, D={D}: step {trainer.step}/{config.steps}; "
        f"{active_plan['mode']}, microbatch={active_plan['microbatch']}, compile={active_plan['compiled']}"
    )
    try:
        if checkpoint is None:
            save_progress()  # A known-good step zero exists before any optimizer update.
        block_started, block_step = time.monotonic(), trainer.step
        while trainer.step < config.steps:
            recovery_plan = None
            updating = True
            try:
                losses = trainer.train_step()
                updating = False
            except torch.cuda.OutOfMemoryError:
                recovery_plan = next_memory_plan(active_plan)
                print(
                    f"CUDA OOM: rolling back to saved progress; next mode={recovery_plan['mode']}, "
                    f"microbatch={recovery_plan['microbatch']}, compile={recovery_plan['compiled']}"
                )
            except RuntimeError as exc:
                if not active_plan["compiled"]:
                    raise
                recovery_plan = dict(active_plan, compiled=False)
                print(f"Compiled execution failed ({type(exc).__name__}); restoring checkpoint in eager FP32.")
            if recovery_plan is not None:
                del trainer
                trainer = None
                release_memory()
                checkpoint = load_artifact(config, D, seed)
                active_plan = recovery_plan
                trainer = GroupTrainer(config, D, seed, active_plan)
                trainer.restore(checkpoint)
                prior_seconds = trainer.elapsed_seconds
                prior_train_seconds = trainer.train_elapsed_seconds
                non_train_delta = 0.0
                start = time.monotonic()
                updating = False
                block_started, block_step = time.monotonic(), trainer.step
                continue

            log_now = trainer.step == 1 or trainer.step % config.log_every == 0 or trainer.step == config.steps
            if log_now:
                synchronize(config.device)
                seconds_per_step = (time.monotonic() - block_started) / max(1, trainer.step - block_step)
                if trainer.step - block_step >= min(10, config.log_every) and trainer.step > 1:
                    active_plan["seconds_per_step"] = max(active_plan["seconds_per_step"], seconds_per_step)
                trainer.plan.update(active_plan)
                log_t0 = time.monotonic()
                _, val_values = trainer.log(losses)
                non_train_delta += time.monotonic() - log_t0
                labels = "/".join(p.removesuffix("-pred") for p in trainer.pred_types)
                print(
                    f"  {trainer.step:5d}/{config.steps}: val {labels}="
                    + "/".join(f"{v:.5f}" for v in val_values)
                    + f"; {seconds_per_step:.4f} s/update"
                )
                block_started, block_step = time.monotonic(), trainer.step
            is_milestone = trainer.step in milestone_set
            if (trainer.step % config.checkpoint_every == 0 or is_milestone) and trainer.step < config.steps:
                io_t0 = time.monotonic()
                ckpt_payload = save_progress()
                if is_milestone:
                    save_milestone_if_needed(ckpt_payload)
                non_train_delta += time.monotonic() - io_t0

        synchronize(config.device)
        ckpt_payload = save_progress()  # Allows sampling-only resume if finalization is interrupted.
        payload = finish_group(trainer)
        update_timing(include_train=False)
        payload["group"] = _group_metadata(config, seed, D, trainer, active_plan)
        save_artifact(config, payload, "result")
        if trainer.step in milestone_set:
            save_milestone_artifact(config, ckpt_payload, trainer.step, kind="checkpoint")
            if config.evaluate_milestones:
                save_milestone_artifact(config, payload, trainer.step, kind="result")
        return payload
    except BaseException:
        if not updating:
            try:
                save_progress()
            except Exception as save_error:
                print(f"Could not write emergency checkpoint: {save_error}. Previous generation retained.")
        raise
    finally:
        del trainer
        release_memory()


def run_sweep(config):
    """Run every configured job; return records keyed by (seed, D, prediction_type)."""
    prepare_output(config)
    apply_config(config)
    results = load_results(config)
    plans = {}
    stop_reason = "All requested seeds completed"
    started = time.monotonic()
    try:
        for seed in config.seeds:
            pending = [
                D
                for D in config.dimensions
                if not all((seed, D, pred) in results for pred in config.prediction_types)
            ]
            if not pending:
                print(f"seed={seed}: already complete; skipping")
                continue
            print(f"seed={seed}: {len(pending)} unfinished dimension groups")
            for D in pending:
                if D not in plans:
                    plans.update(benchmark_sweep(config, dimensions=(D,)))
                payload = run_group(config, D, seed, plans[D])
                for pred, record in payload["records"].items():
                    results[(seed, D, pred)] = dict(record, group=payload["group"])
            export_reports(config, results, milestone_results=load_milestone_results(config))
    except KeyboardInterrupt:
        stop_reason = "Interrupted. Resume with the same output directory and settings."
        print(stop_reason)
    except Exception as exc:
        stop_reason = f"Failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        if stop_reason != "All requested seeds completed":
            results = load_results(config)
        tables = export_reports(config, results, milestone_results=load_milestone_results(config))
        elapsed_seconds = time.monotonic() - started
        atomic_json(
            Path(config.output_dir) / "last_run.json",
            dict(
                status=stop_reason,
                elapsed_seconds=elapsed_seconds,
                completed_jobs=len(results),
            ),
        )
    total_jobs = len(config.seeds) * len(config.dimensions) * len(config.prediction_types)
    print(f"Completed jobs: {len(results)}/{total_jobs}; this run took {elapsed_seconds / 60:.1f} minutes")
    print(f"Results saved to {config.output_dir}")
    return dict(results=results, status=stop_reason, elapsed_seconds=elapsed_seconds, **tables)
