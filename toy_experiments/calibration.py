"""Runtime calibration with numerical parity checks and memory fallbacks."""

import time
from pathlib import Path

import numpy as np
import torch

from .checkpoints import atomic_json, completed_group, load_artifact, read_json
from .config import hardware_info, signature
from .grouped import GroupTrainer, eager_plan
from .runtime import cpu_tree, preserved_rng, release_memory, synchronize


def microbatch_candidates(batch_size):
    sizes = []
    while batch_size >= 1:
        sizes.append(batch_size)
        batch_size //= 2
    return sizes

def remaining_updates(config, D):
    total = 0
    for seed in config.seeds:
        if completed_group(config, D, seed) is not None:
            continue
        checkpoint = load_artifact(config, D, seed, quiet=True)
        total += config.steps - (checkpoint["step"] if checkpoint else 0)
    return total

def timed_trial(config, D, plan):
    trainer = None
    try:
        if config.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(config.device)
        trainer = GroupTrainer(config, D, config.seeds[0], plan)
        synchronize(config.device)
        start = time.monotonic()
        first_losses = trainer.train_step()
        synchronize(config.device)
        first_seconds = time.monotonic() - start
        first = dict(losses=first_losses.cpu(), params=cpu_tree(trainer.params),
                     grads={k: p.grad.detach().cpu().clone() for k, p in trainer.params.items()})
        for _ in range(config.benchmark_warmup):
            trainer.train_step()
        times = []
        for _ in range(config.benchmark_repeats):
            synchronize(config.device)
            start = time.monotonic()
            for _ in range(config.benchmark_steps):
                trainer.train_step()
            synchronize(config.device)
            times.append((time.monotonic() - start) / config.benchmark_steps)
        seconds = float(np.median(times))
        return dict(plan, seconds_per_step=seconds, startup_seconds=max(0.0, first_seconds - seconds),
                    peak_gpu_mb=trainer.peak_gpu_mb, _first=first)
    finally:
        del trainer
        release_memory()

def compare_trial(candidate, baseline):
    torch.testing.assert_close(candidate["_first"]["losses"], baseline["_first"]["losses"],
                               rtol=2e-5, atol=2e-6)
    for name in baseline["_first"]["params"]:
        torch.testing.assert_close(candidate["_first"]["params"][name], baseline["_first"]["params"][name],
                                   rtol=2e-4, atol=1e-5)
        torch.testing.assert_close(candidate["_first"]["grads"][name], baseline["_first"]["grads"][name],
                                   rtol=2e-4, atol=2e-6)


def calibrate_dimension(config, D, updates_left):
    candidates, failures = [], []
    baseline = None
    with preserved_rng():
        for mode in (("sequential",) if config.device == "mps" else ("sequential", "vectorized")):
            eager = None
            for microbatch in microbatch_candidates(config.batch_size):
                plan = eager_plan(config, mode, microbatch)
                try:
                    eager = timed_trial(config, D, plan)
                    if baseline is not None:
                        compare_trial(eager, baseline)
                    else:
                        baseline = eager
                    candidates.append(eager)
                    break
                except torch.cuda.OutOfMemoryError:
                    failures.append(dict(mode=mode, compiled=False, microbatch=microbatch, reason="CUDA OOM"))
                    release_memory()
                except AssertionError:
                    failures.append(dict(mode=mode, compiled=False, microbatch=microbatch, reason="Numerical parity check failed"))
                    eager = None
                    break
            if eager is None:
                if mode == "sequential":
                    raise RuntimeError(f"D={D}: sequential FP32 does not fit even at microbatch 1")
                continue
            if config.try_compile and config.device.startswith("cuda"):
                plan = dict(eager, compiled=True)
                plan.pop("_first", None)
                try:
                    compiled = timed_trial(config, D, plan)
                    compare_trial(compiled, baseline)
                    eager_total = eager["startup_seconds"] + updates_left * eager["seconds_per_step"]
                    compiled_total = compiled["startup_seconds"] + updates_left * compiled["seconds_per_step"]
                    if compiled_total < eager_total:
                        candidates.append(compiled)
                    else:
                        failures.append(dict(mode=mode, compiled=True, reason="Compilation does not amortize"))
                except (RuntimeError, AssertionError, NotImplementedError) as exc:
                    failures.append(dict(mode=mode, compiled=True,
                                         reason=f"{type(exc).__name__}: {str(exc)[:240]}"))
                    release_memory()
        score = lambda row: row["startup_seconds"] + updates_left * row["seconds_per_step"]
        sequential = min((p for p in candidates if p["mode"] == "sequential"), key=score)
        vectorized = [p for p in candidates if p["mode"] == "vectorized"]
        selected = sequential
        if vectorized:
            best_vectorized = min(vectorized, key=score)
            if (best_vectorized["seconds_per_step"] <= sequential["seconds_per_step"] / 1.1
                    and score(best_vectorized) < score(sequential)):
                selected = best_vectorized
        selected = {k: v for k, v in selected.items() if not k.startswith("_")}
    trials = [{k: v for k, v in p.items() if not k.startswith("_")} for p in candidates]
    print(f"D={D}: {selected['mode']}, compile={selected['compiled']}, microbatch={selected['microbatch']}; "
          f"{selected['seconds_per_step']:.4f} s / three-model update")
    return dict(selected=selected, trials=trials, rejected=failures)

def benchmark_sweep(config, dimensions=None):
    path = Path(config.output_dir) / "calibration.json"
    fingerprint = dict(signature=signature(config), hardware=hardware_info(config),
                       try_compile=config.try_compile, prefer_fused_adam=config.prefer_fused_adam,
                       warmup=config.benchmark_warmup, measured=config.benchmark_steps,
                       repeats=config.benchmark_repeats)
    cache = read_json(path, {})
    if cache.get("fingerprint") != fingerprint:
        cache = dict(fingerprint=fingerprint, dimensions={})
    plans = {}
    for D in (config.dimensions if dimensions is None else dimensions):
        # Completed dimensions need no GPU calibration on resume.
        updates = remaining_updates(config, D)
        unfinished = any(completed_group(config, D, seed) is None for seed in config.seeds)
        if not unfinished:
            continue
        if updates == 0:
            # Only sampling/export remains; there is no training speed to benchmark.
            plans[D] = dict(eager_plan(config, "sequential", 1),
                            seconds_per_step=0.0, startup_seconds=0.0)
            continue
        if str(D) not in cache["dimensions"]:
            cache["dimensions"][str(D)] = calibrate_dimension(config, D, updates)
            atomic_json(path, cache)
        plans[D] = dict(cache["dimensions"][str(D)]["selected"])
        # A cached compile choice may no longer amortize near the end of a resumed sweep.
        selected = plans[D]
        if selected["compiled"]:
            eager = next((p for p in cache["dimensions"][str(D)]["trials"]
                          if not p["compiled"] and p["mode"] == selected["mode"]), None)
            if eager and (selected["startup_seconds"] + updates * selected["seconds_per_step"]
                          >= eager["startup_seconds"] + updates * eager["seconds_per_step"]):
                plans[D].update(eager)
    return plans
