# MixPPO

A modular research implementation of Proximal Policy Optimization (PPO) with a multivariate Gaussian mixture policy.

This refactor keeps the original experiment script intact and introduces a separate implementation under the `mixppo` package. The first goal is a clear, testable **correctness baseline**. Distribution micro-optimizations and research regularizers can be added after profiling.

## Correctness baseline vs paper reproduction

`mixppo/` + `train.py` are **not** a drop-in reproduction of the published T-MGMM / original CleanRL experiment.

| Topic | This baseline | Historical / paper-oriented code |
| --- | --- | --- |
| PPO ratio | Marginal mixture `log π(a\|s)` | Same intent, but older script mixed other terms |
| Internal KL regularizer | Omitted until the objective is precisely specified | Present in `ppo_continuous_action_multivar_gmm_inkl_ratio.py` |
| Entropy bonus | Disabled; no fake mixture-entropy surrogate | Weighted component entropy (conditional entropy) |
| Action bounds | Tanh + affine with Jacobian | `ClipAction` on unbounded Gaussian samples |
| Obs / reward norm | CleanRL-style running normalization (default on) | Present in the original CleanRL script |
| Covariance | State-independent Cholesky per component | Same design in the historical script |

Use this package for correctness, benchmarks, and ablations. Treat `ppo_continuous_action_multivar_gmm_inkl_ratio.py` as the historical reference. A future branch can re-introduce a **named**, tested internal regularizer if the goal is paper-faithful reproduction rather than a clean baseline.

## What changed in the modular package

- PPO uses the marginal mixture log probability, not only the probability of the sampled component.
- Full covariance matrices are represented by trainable Cholesky factors (`scale_tril`).
- Distribution, Actor-Critic, rollout storage, PPO update logic, env helpers, and train/eval entry points are separated.
- Bounded Box actions use a Tanh + affine transformed distribution with the correct change-of-variables Jacobian.
- GAE distinguishes true termination from time-limit truncation and bootstraps from the final observation on truncation.
- `make_env` seeds action/observation spaces; optional observation and reward normalization match common PPO practice.
- `eval.py` loads a checkpoint (and frozen `obs_rms` when used) without depending on the training loop.

See `docs/algorithm_notes.md` for migration decisions.

## Install

Python 3.10+ is recommended.

    python -m venv .venv
    # Windows: .venv\Scripts\activate
    # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt

For MuJoCo environments such as HalfCheetah, install the optional extra:

    pip install -r requirements-mujoco.txt

## Train

Small smoke test:

    python train.py --env-id Pendulum-v1 --total-timesteps 20000 --num-envs 1 --num-steps 256 --num-minibatches 4 --update-epochs 2 --num-components 2

Longer MuJoCo run:

    python train.py --env-id HalfCheetah-v5 --total-timesteps 1000000 --num-envs 1 --num-steps 2048 --num-minibatches 32 --update-epochs 10 --num-components 4

Disable normalization if you need an unnormalized ablation:

    python train.py --env-id Pendulum-v1 --no-normalize-obs --no-normalize-reward

TensorBoard logs are written to `runs/`.

## Evaluate

    python eval.py --checkpoint runs/<run-name>/mixppo.pt --episodes 10

Deterministic evaluation uses the highest-weight component mean mapped through the tanh+affine transform:

    python eval.py --checkpoint runs/<run-name>/mixppo.pt --deterministic

## Test

    pytest -q

## Benchmark (multi-seed K comparison)

Pendulum CPU example (K=1 vs K=4, seeds 1/2/3):

    PYTHONPATH=. python3 scripts/run_k_benchmark.py \
      --env-id Pendulum-v1 --ks 1 4 --seeds 1 2 3 \
      --total-timesteps 200000 --num-envs 2 --num-steps 512 \
      --num-minibatches 8 --update-epochs 10 --eval-episodes 5 \
      --no-cuda --tag pendulum-k1k4 --output-dir benchmarks

HalfCheetah GPU example (same K comparison; use `--resume` to continue after interrupts):

    python scripts/run_k_benchmark.py \
      --env-id HalfCheetah-v5 --ks 1 4 --seeds 1 2 3 \
      --total-timesteps 1000000 --num-envs 1 --num-steps 2048 \
      --num-minibatches 32 --update-epochs 10 --eval-episodes 5 \
      --tag halfcheetah-k1k4 --output-dir benchmarks --resume

Writes per-run metrics and `summary.json` under `benchmarks/`.

## Current design choices

- Full covariance is state-independent, with one Cholesky factor per mixture component. This is a baseline limit, not the final expressivity target.
- Initial component scale defaults to 0.5 in normalized action coordinates.
- Exact GMM entropy is not approximated by the weighted sum of component entropies. No entropy bonus is enabled in this baseline.
- The implementation expects finite, non-degenerate continuous Box action bounds.
- Gymnasium vector environments use explicit `SAME_STEP` autoreset semantics so a reset-only transition is never inserted into the rollout.

## Project layout

    mixppo/
      distributions.py
      networks.py
      buffer.py
      ppo.py
      env_factory.py
    tests/
    docs/
      algorithm_notes.md
    train.py
    eval.py

The original `ppo_continuous_action_multivar_gmm_inkl_ratio.py` remains as the historical reference implementation.
