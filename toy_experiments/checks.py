"""Small numerical, resume, corruption-recovery, milestone, and orchestration checks."""

import io
import tempfile
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import torch

from .checkpoints import IncompatibleCheckpoint, group_dir, load_artifact, milestone_path, save_artifact
from .config import D_LIST, PRED_TYPES, SweepConfig, apply_config
from .data import make_projection
from .experiment import run_experiment
from .grouped import GroupTrainer, eager_plan, finish_group
from .losses import compute_v_loss
from .reporting import export_reports
from .runtime import cpu_tree, preserved_rng, release_memory, seed_all
from .sweep import run_sweep


def run_correctness_checks():
    """Small meaningful tests; RNG state and thread settings are restored afterward."""
    rows = []
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with preserved_rng(), tempfile.TemporaryDirectory(prefix="jit_checks_") as temp:
            base = replace(
                SweepConfig(),
                dimensions=(16,),
                seeds=(42,),
                steps=3,
                batch_size=6,
                val_samples=12,
                test_samples=12,
                generated_samples=12,
                eval_batch_size=6,
                sampling_steps=3,
                device="cpu",
                output_dir=temp,
                try_compile=False,
                prefer_fused_adam=False,
                log_every=1,
                checkpoint_every=1,
                milestone_steps=(2,),
                evaluate_milestones=True,
                denoising_eval_times=(0.2, 0.8),
                benchmark_warmup=0,
                benchmark_steps=1,
                benchmark_repeats=1,
            )
            apply_config(base)
            trainer = GroupTrainer(base, 16, 42, eager_plan(base, "vectorized"))
            for p in trainer.params.values():
                assert torch.equal(p[0], p[1]) and torch.equal(p[0], p[2])
            references = [trainer.model(i) for i in range(3)]
            optimizers = [
                torch.optim.Adam(m.parameters(), lr=base.lr, betas=base.betas, fused=False)
                for m in references
            ]
            batch = trainer.draw_batch()
            grouped_losses = trainer.accumulate(batch)
            grouped_gradients = {k: p.grad.clone() for k, p in trainer.params.items()}
            for i, (model, optimizer, pred) in enumerate(zip(references, optimizers, base.prediction_types)):
                optimizer.zero_grad(set_to_none=True)
                loss = compute_v_loss(model, *batch, pred_type=pred, denominator_eps=1e-12)
                loss.backward()
                torch.testing.assert_close(grouped_losses[i], loss, rtol=2e-5, atol=2e-6)
                for name, p in model.named_parameters():
                    torch.testing.assert_close(grouped_gradients[name][i], p.grad, rtol=2e-4, atol=2e-6)

            micro = GroupTrainer(base, 16, 42, eager_plan(base, "vectorized", 4))
            micro_losses = micro.accumulate(batch)
            torch.testing.assert_close(micro_losses, grouped_losses, rtol=2e-5, atol=2e-6)
            for name, p in micro.params.items():
                torch.testing.assert_close(p.grad, grouped_gradients[name], rtol=2e-4, atol=2e-6)
            trainer.optimizer.step()
            for i, optimizer in enumerate(optimizers):
                optimizer.step()
                for name, p in references[i].named_parameters():
                    torch.testing.assert_close(trainer.params[name][i], p, rtol=2e-4, atol=1e-5)
            rows.append(dict(check="Grouped losses, gradients, Adam; uneven microbatch equivalence", result="PASS"))

            # Compare whole RNG/data/update trajectories with the independent sequential reference.
            trainer = GroupTrainer(base, 16, 42, eager_plan(base, "vectorized"))
            for _ in range(base.steps):
                trainer.log(trainer.train_step())
            grouped_result = finish_group(trainer)
            for pred in base.prediction_types:
                with redirect_stdout(io.StringIO()):
                    ref_model, _, _, _, _, ref_ambient = run_experiment(
                        D=16, pred_type=pred, steps=base.steps, device="cpu", log_every=1, seed=42, config=base
                    )
                for name, p in ref_model.state_dict().items():
                    torch.testing.assert_close(
                        grouped_result["records"][pred]["model_state_dict"][name], p, rtol=2e-4, atol=1e-5
                    )
                torch.testing.assert_close(
                    grouped_result["records"][pred]["samples_D"], ref_ambient, rtol=3e-4, atol=2e-5
                )
            p42 = make_projection(16, 2, seed=42, nested=True, per_seed=True)
            seed_all(43)
            assert torch.equal(p42, make_projection(16, 2, seed=42, nested=True, per_seed=True))
            rows.append(dict(check="Paired RNG and sampling match the sequential reference; fixed projections", result="PASS"))

            # Resume exactly on the same device, including fixed validation, isolated train RNG, and milestones.
            checkpoint_config = replace(base, output_dir=str(Path(temp) / "resume"))
            first = GroupTrainer(checkpoint_config, 16, 42, eager_plan(base, "vectorized"))
            first.log(first.train_step())
            save_artifact(checkpoint_config, first.checkpoint())
            saved_validation = cpu_tree(first.validation)
            for _ in range(2):
                first.log(first.train_step())
            expected = cpu_tree(first.params)
            checkpoint = load_artifact(checkpoint_config, 16, 42)
            resumed = GroupTrainer(checkpoint_config, 16, 42, checkpoint["plan"])
            resumed.restore(checkpoint)
            for a, b in zip(resumed.validation, saved_validation):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            for _ in range(2):
                resumed.log(resumed.train_step())
            for name, p in resumed.params.items():
                torch.testing.assert_close(p, expected[name], rtol=0, atol=0)
            save_artifact(checkpoint_config, resumed.checkpoint())
            path = group_dir(checkpoint_config, 16, 42) / "checkpoint.pt"
            path.write_bytes(b"deliberately truncated test checkpoint")
            with redirect_stdout(io.StringIO()):
                assert load_artifact(checkpoint_config, 16, 42)["step"] == 1
            try:
                load_artifact(replace(checkpoint_config, lr=1e-3), 16, 42)
            except IncompatibleCheckpoint:
                pass
            else:
                raise AssertionError("Mismatched checkpoint was accepted")
            rows.append(dict(check="Exact CPU resume, validation restoration, corruption recovery, mismatch rejection", result="PASS"))

            # Orchestration smoke test: milestones + extending steps (2 -> 4) + skipping + partial reports.
            smoke = replace(
                base,
                dimensions=tuple(D_LIST),
                seeds=(42, 43),
                steps=2,
                batch_size=8,
                val_samples=16,
                test_samples=16,
                generated_samples=16,
                eval_batch_size=8,
                milestone_steps=(2,),
                output_dir=str(Path(temp) / "smoke"),
            )
            with redirect_stdout(io.StringIO()):
                output = run_sweep(smoke)
                assert len(output["results"]) == len(D_LIST) * 3 * len(smoke.seeds)
                assert milestone_path(smoke, D_LIST[0], 42, 2, kind="checkpoint").is_file()
                assert milestone_path(smoke, D_LIST[0], 42, 2, kind="result").is_file()
                artifact = group_dir(smoke, D_LIST[0], 42) / "result.pt"
                before = artifact.stat().st_mtime_ns
                repeated = run_sweep(smoke)
                assert artifact.stat().st_mtime_ns == before
                assert len(repeated["results"]) == len(output["results"])
                partial = {k: v for k, v in output["results"].items() if k[0] == 42 and k[1] == D_LIST[0]}
                tables = export_reports(smoke, partial)
                assert len(tables["quality"]) == 3 and tables["balanced_summary"].empty
                extended = run_sweep(replace(smoke, steps=4))
                assert all(rec["step"] == 4 for rec in extended["results"].values())
            rows.append(dict(check="Multi-D orchestration, milestones, 2->4 step resume, skipping, partial reports", result="PASS"))
    finally:
        torch.set_num_threads(original_threads)
        release_memory()
    return rows
