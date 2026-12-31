#!/usr/bin/env python3
"""Multi-seed MixPPO benchmark: compare mixture size K and ablations on wall-clock, return, and GMM diagnostics.

HalfCheetah / MuJoCo multi-worker CPU example (recommended on multi-core Colab / workstations):

    python scripts/run_k_benchmark.py \
      --env-id HalfCheetah-v5 --ks 1 2 4 8 --seeds 1 2 3 \
      --total-timesteps 1000000 --num-envs 4 --num-steps 512 \
      --num-minibatches 32 --update-epochs 10 --eval-episodes 5 \
      --no-cuda --workers 6 --torch-num-threads 1 \
      --tag halfcheetah-k1248 --output-dir benchmarks --resume
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path(__file__).resolve().parents[1]
GMM_DIAG_KEYS = (
    "effective_k",
    "weight_entropy",
    "max_weight",
    "min_weight",
    "mean_pairwise_dist",
    "mean_diag_scale",
    "cond_entropy",
    "mutual_info",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", type=str, default="Pendulum-v1")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--total-timesteps", type=int, default=200_000)
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--num-steps", type=int, default=512)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--initial-scale", type=float, default=0.5)
    parser.add_argument("--cov-type", type=str, choices=["full", "diag"], default="full")
    parser.add_argument("--state-dependent-cov", action="store_true", default=False)
    parser.add_argument("--mi-coef", type=float, default=0.0)
    parser.add_argument("--weight-ent-coef", type=float, default=0.0)
    parser.add_argument("--mi-samples", type=int, default=1)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument(
        "--eval-deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also evaluate each checkpoint deterministically (argmax component mean).",
    )
    parser.add_argument("--output-dir", type=str, default="benchmarks")
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--no-cuda", action="store_true", default=False)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of (K, seed) runs to execute concurrently.",
    )
    parser.add_argument(
        "--torch-num-threads",
        type=int,
        default=None,
        help="Threads per worker process (defaults to 1 automatically when --workers > 1).",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Only train and parse TensorBoard (faster smoke).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing per-run benchmark_metrics.json when train_returncode==0 (backfilling deterministic eval if missing).",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be at least 1.")
    if args.torch_num_threads is not None and args.torch_num_threads < 1:
        parser.error("torch-num-threads must be at least 1.")
    return args


def scalar_events(run_dir: Path, tag: str) -> list[tuple[int, float]]:
    event_files = list(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        return []
    acc = EventAccumulator(str(run_dir))
    acc.Reload()
    if tag not in acc.Tags().get("scalars", []):
        return []
    return [(int(e.step), float(e.value)) for e in acc.Scalars(tag)]


def summarize_returns(values: list[float], window: int = 20) -> dict:
    if not values:
        return {
            "count": 0,
            "mean_all": None,
            "mean_first_window": None,
            "mean_last_window": None,
            "best": None,
            "last": None,
            "improved": None,
        }
    first = values[: min(window, len(values))]
    last = values[-min(window, len(values)) :]
    improved = statistics.fmean(last) - statistics.fmean(first)
    return {
        "count": len(values),
        "mean_all": statistics.fmean(values),
        "mean_first_window": statistics.fmean(first),
        "mean_last_window": statistics.fmean(last),
        "best": max(values),
        "last": values[-1],
        "improved": improved,
    }


def _run_eval_checkpoint(
    *,
    checkpoint: Path,
    eval_episodes: int,
    seed: int,
    no_cuda: bool,
    deterministic: bool,
    log_path: Path,
    env: dict[str, str],
) -> dict:
    eval_cmd = [
        sys.executable,
        str(ROOT / "eval.py"),
        "--checkpoint",
        str(checkpoint),
        "--episodes",
        str(eval_episodes),
        "--seed",
        str(1000 + seed),
    ]
    if deterministic:
        eval_cmd.append("--deterministic")
    if no_cuda:
        eval_cmd.append("--no-cuda")
    with log_path.open("w", encoding="utf-8") as log_handle:
        eval_proc = subprocess.run(
            eval_cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    eval_text = log_path.read_text(encoding="utf-8", errors="replace")
    mean_return = None
    for line in eval_text.splitlines():
        if line.startswith("mean_return="):
            mean_return = float(line.split("=")[1].split()[0])
    return {
        "returncode": eval_proc.returncode,
        "mean_return": mean_return,
        "stdout_tail": eval_text[-1000:],
        "stderr_tail": "",
    }


def run_one(
    *,
    env_id: str,
    k: int,
    seed: int,
    total_timesteps: int,
    num_envs: int,
    num_steps: int,
    num_minibatches: int,
    update_epochs: int,
    learning_rate: float,
    initial_scale: float,
    cov_type: str,
    state_dependent_cov: bool,
    mi_coef: float,
    weight_ent_coef: float,
    mi_samples: int,
    eval_episodes: int,
    eval_deterministic: bool,
    output_dir: Path,
    no_cuda: bool,
    torch_num_threads: int | None,
    skip_eval: bool,
    resume: bool,
) -> dict:
    run_name = f"{env_id}__k{k}__seed{seed}"
    tb_dir = output_dir / "runs" / run_name
    metrics_path = tb_dir / "benchmark_metrics.json"
    tb_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    if torch_num_threads is not None:
        threads_str = str(torch_num_threads)
        env["OMP_NUM_THREADS"] = threads_str
        env["MKL_NUM_THREADS"] = threads_str
        env["OPENBLAS_NUM_THREADS"] = threads_str
        env["NUMEXPR_NUM_THREADS"] = threads_str

    checkpoint = tb_dir / "mixppo.pt"
    if resume and metrics_path.exists():
        cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        if cached.get("train_returncode") == 0:
            if (
                not skip_eval
                and eval_deterministic
                and cached.get("eval_deterministic") is None
                and checkpoint.exists()
            ):
                print(f"[backfill-det-eval] {run_name}", flush=True)
                cached["eval_deterministic"] = _run_eval_checkpoint(
                    checkpoint=checkpoint,
                    eval_episodes=eval_episodes,
                    seed=seed,
                    no_cuda=no_cuda,
                    deterministic=True,
                    log_path=tb_dir / "eval_deterministic.log",
                    env=env,
                )
                metrics_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
            else:
                print(f"[skip] {run_name}: reuse {metrics_path}", flush=True)
            return cached

    cmd = [
        sys.executable,
        str(ROOT / "train.py"),
        "--env-id",
        env_id,
        "--total-timesteps",
        str(total_timesteps),
        "--num-envs",
        str(num_envs),
        "--num-steps",
        str(num_steps),
        "--num-minibatches",
        str(num_minibatches),
        "--update-epochs",
        str(update_epochs),
        "--learning-rate",
        str(learning_rate),
        "--initial-scale",
        str(initial_scale),
        "--cov-type",
        cov_type,
        "--mi-coef",
        str(mi_coef),
        "--weight-ent-coef",
        str(weight_ent_coef),
        "--mi-samples",
        str(mi_samples),
        "--num-components",
        str(k),
        "--seed",
        str(seed),
        "--run-name",
        run_name,
        "--save-model",
    ]
    if state_dependent_cov:
        cmd.append("--state-dependent-cov")
    if no_cuda:
        cmd.append("--no-cuda")
    if torch_num_threads is not None:
        cmd.extend(["--torch-num-threads", str(torch_num_threads)])

    # train.py writes runs/{run_name} relative to CWD; keep artifacts under output_dir.
    train_log = tb_dir / "train.log"
    started = time.perf_counter()
    print(f"[run] {run_name}: {' '.join(cmd)}", flush=True)
    with train_log.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.run(
            cmd,
            cwd=str(output_dir),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    wall_seconds = time.perf_counter() - started
    train_log_tail = train_log.read_text(encoding="utf-8", errors="replace")[-2000:]

    returns = [v for _, v in scalar_events(tb_dir, "charts/episodic_return")]
    lengths = [v for _, v in scalar_events(tb_dir, "charts/episodic_length")]
    sps_series = [v for _, v in scalar_events(tb_dir, "charts/SPS")]
    return_stats = summarize_returns(returns)

    gmm_final: dict[str, float | None] = {}
    for key in GMM_DIAG_KEYS:
        series = scalar_events(tb_dir, f"gmm/{key}")
        gmm_final[key] = series[-1][1] if series else None

    eval_stats = None
    eval_det_stats = None
    if not skip_eval and proc.returncode == 0 and checkpoint.exists():
        eval_stats = _run_eval_checkpoint(
            checkpoint=checkpoint,
            eval_episodes=eval_episodes,
            seed=seed,
            no_cuda=no_cuda,
            deterministic=False,
            log_path=tb_dir / "eval.log",
            env=env,
        )
        if eval_deterministic:
            eval_det_stats = _run_eval_checkpoint(
                checkpoint=checkpoint,
                eval_episodes=eval_episodes,
                seed=seed,
                no_cuda=no_cuda,
                deterministic=True,
                log_path=tb_dir / "eval_deterministic.log",
                env=env,
            )

    result = {
        "env_id": env_id,
        "k": k,
        "seed": seed,
        "total_timesteps": total_timesteps,
        "cov_type": cov_type,
        "state_dependent_cov": state_dependent_cov,
        "mi_coef": mi_coef,
        "weight_ent_coef": weight_ent_coef,
        "wall_seconds": wall_seconds,
        "sps_final": sps_series[-1] if sps_series else None,
        "sps_mean": statistics.fmean(sps_series) if sps_series else None,
        "train_returncode": proc.returncode,
        "return_stats": return_stats,
        "gmm_final": gmm_final,
        "episode_count": len(returns),
        "mean_episode_length": statistics.fmean(lengths) if lengths else None,
        "eval": eval_stats,
        "eval_deterministic": eval_det_stats,
        "run_dir": str(tb_dir),
        "stdout_tail": train_log_tail,
        "stderr_tail": "",
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    det_mean = eval_det_stats["mean_return"] if eval_det_stats else None
    print(
        f"[done] {run_name}: wall={wall_seconds:.1f}s "
        f"last={return_stats['mean_last_window']} "
        f"eval={eval_stats['mean_return'] if eval_stats else None} "
        f"eval_det={det_mean} "
        f"eff_k={gmm_final.get('effective_k')} "
        f"mi={gmm_final.get('mutual_info')} "
        f"sps={result['sps_final']} rc={proc.returncode}",
        flush=True,
    )
    if proc.returncode != 0:
        print(train_log_tail[-1500:], flush=True)
    return result


def aggregate(rows: list[dict]) -> dict:
    by_k: dict[int, list[dict]] = {}
    for row in rows:
        by_k.setdefault(row["k"], []).append(row)

    summary = {}
    for k, items in sorted(by_k.items()):
        walls = [r["wall_seconds"] for r in items]
        sps = [r["sps_final"] for r in items if r["sps_final"] is not None]
        last_windows = [
            r["return_stats"]["mean_last_window"]
            for r in items
            if r["return_stats"].get("mean_last_window") is not None
        ]
        first_windows = [
            r["return_stats"]["mean_first_window"]
            for r in items
            if r["return_stats"].get("mean_first_window") is not None
        ]
        improved = [
            r["return_stats"]["improved"]
            for r in items
            if r["return_stats"].get("improved") is not None
        ]
        eval_means = [
            r["eval"]["mean_return"]
            for r in items
            if r.get("eval") and r["eval"].get("mean_return") is not None
        ]
        eval_det_means = [
            r["eval_deterministic"]["mean_return"]
            for r in items
            if r.get("eval_deterministic")
            and r["eval_deterministic"].get("mean_return") is not None
        ]
        gmm_summary = {}
        for key in GMM_DIAG_KEYS:
            vals = [
                r["gmm_final"][key]
                for r in items
                if r.get("gmm_final") and r["gmm_final"].get(key) is not None
            ]
            gmm_summary[key] = statistics.fmean(vals) if vals else None

        summary[str(k)] = {
            "n": len(items),
            "wall_seconds_mean": statistics.fmean(walls),
            "wall_seconds_std": statistics.pstdev(walls) if len(walls) > 1 else 0.0,
            "sps_mean": statistics.fmean(sps) if sps else None,
            "train_first_window_return_mean": statistics.fmean(first_windows) if first_windows else None,
            "train_last_window_return_mean": statistics.fmean(last_windows) if last_windows else None,
            "train_last_window_return_std": statistics.pstdev(last_windows) if len(last_windows) > 1 else 0.0,
            "train_improved_mean": statistics.fmean(improved) if improved else None,
            "eval_mean_return_mean": statistics.fmean(eval_means) if eval_means else None,
            "eval_mean_return_std": statistics.pstdev(eval_means) if len(eval_means) > 1 else 0.0,
            "eval_deterministic_mean_return_mean": statistics.fmean(eval_det_means) if eval_det_means else None,
            "eval_deterministic_mean_return_std": statistics.pstdev(eval_det_means) if len(eval_det_means) > 1 else 0.0,
            "gmm_final_mean": gmm_summary,
        }
    return summary


def main() -> None:
    args = parse_args()
    tag = args.tag or time.strftime("%Y%m%d-%H%M%S")
    output_dir = (ROOT / args.output_dir / f"{args.env_id}__{tag}").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch_threads = (
        args.torch_num_threads
        if args.torch_num_threads is not None
        else (1 if args.workers > 1 else None)
    )
    jobs = [(k, seed) for k in args.ks for seed in args.seeds]

    def _run_job(k: int, seed: int) -> dict:
        return run_one(
            env_id=args.env_id,
            k=k,
            seed=seed,
            total_timesteps=args.total_timesteps,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            num_minibatches=args.num_minibatches,
            update_epochs=args.update_epochs,
            learning_rate=args.learning_rate,
            initial_scale=args.initial_scale,
            cov_type=args.cov_type,
            state_dependent_cov=args.state_dependent_cov,
            mi_coef=args.mi_coef,
            weight_ent_coef=args.weight_ent_coef,
            mi_samples=args.mi_samples,
            eval_episodes=args.eval_episodes,
            eval_deterministic=args.eval_deterministic,
            output_dir=output_dir,
            no_cuda=args.no_cuda,
            torch_num_threads=torch_threads,
            skip_eval=args.skip_eval,
            resume=args.resume,
        )

    rows: list[dict] = []
    if args.workers == 1 or len(jobs) <= 1:
        for k, seed in jobs:
            rows.append(_run_job(k, seed))
    else:
        print(
            f"[pool] Running {len(jobs)} jobs with workers={args.workers}, "
            f"torch_num_threads={torch_threads}, no_cuda={args.no_cuda}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(_run_job, k, seed): (k, seed) for k, seed in jobs}
            for fut in as_completed(futures):
                rows.append(fut.result())
        rows.sort(key=lambda r: (r["k"], r["seed"]))

    payload = {
        "config": vars(args),
        "output_dir": str(output_dir),
        "runs": rows,
        "summary_by_k": aggregate(rows),
    }
    out_path = output_dir / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary_by_k"], indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
