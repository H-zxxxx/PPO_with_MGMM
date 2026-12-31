# MixPPO

A modular research implementation of Proximal Policy Optimization (PPO) with a multivariate Gaussian mixture policy.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/H-zxxxx/PPO_with_MGMM/blob/refactor/mixppo-colab-ablations/notebooks/mixppo_colab_benchmark.ipynb)

This refactor keeps the original experiment script intact and introduces a separate implementation under the `mixppo` package. The first goal is a clear, testable **correctness baseline**, followed by principled diagnostics, covariance ablations, and multi-environment benchmarks.

## Correctness baseline vs paper reproduction

`mixppo/` + `train.py` are **not** a drop-in reproduction of the published T-MGMM / original CleanRL experiment.

| Topic | This baseline | Historical / paper-oriented code |
| --- | --- | --- |
| PPO ratio | Marginal mixture `log π(a\|s)` | Same intent, but older script mixed other terms |
| Internal KL regularizer | Optional principled MI (`--mi-coef`) & weight-entropy (`--weight-ent-coef`), default `0.0` | Ambiguous estimator in `ppo_continuous_action_multivar_gmm_inkl_ratio.py` |
| Entropy bonus | Disabled; no fake mixture-entropy surrogate | Weighted component entropy (conditional entropy) |
| Action bounds | Tanh + affine with Jacobian | `ClipAction` on unbounded Gaussian samples |
| Obs / reward norm | CleanRL-style running normalization (default on) | Present in the original CleanRL script |
| Covariance | Full or diagonal Cholesky (`--cov-type`), optional `--state-dependent-cov` | State-independent full Cholesky |

Use this package for correctness, benchmarks, and ablations. Treat `ppo_continuous_action_multivar_gmm_inkl_ratio.py` as the historical reference.

## What changed in the modular package

- PPO uses the marginal mixture log probability, not only the probability of the sampled component.
- Full (or diagonal) covariance matrices are represented by trainable Cholesky factors (`scale_tril`), with optional state-conditioned covariance heads.
- Distribution, Actor-Critic, diagnostics/MI estimator, rollout storage, PPO update logic, env helpers, and train/eval entry points are separated.
- Bounded Box actions use a Tanh + affine transformed distribution with the correct change-of-variables Jacobian.
- GAE distinguishes true termination from time-limit truncation and bootstraps from the final observation on truncation.
- `make_env` seeds action/observation spaces; optional observation and reward normalization match common PPO practice.
- `train.py` logs mixture health diagnostics (`gmm/effective_k`, `gmm/weight_entropy`, `gmm/max_weight`, `gmm/mean_pairwise_dist`, `gmm/mean_diag_scale`, `gmm/mutual_info`).
- `eval.py` loads a checkpoint (and frozen `obs_rms` when used) without depending on the training loop.

See [`docs/algorithm_notes.md`](docs/algorithm_notes.md) for migration decisions and [`docs/mixppo-multienv-ablations-report.md`](docs/mixppo-multienv-ablations-report.md) for the latest multi-environment (`Pendulum-v1`, `HalfCheetah-v5`, `Hopper-v5`, `Walker2d-v5`) and ablation findings.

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

Longer MuJoCo run with the best HalfCheetah regularization (`--weight-ent-coef 0.01`):

    python train.py --env-id HalfCheetah-v5 --total-timesteps 1000000 --num-envs 4 --num-steps 512 --num-minibatches 32 --update-epochs 10 --num-components 4 --weight-ent-coef 0.01

Ablation flags (all default to baseline behavior):

    --cov-type {full,diag}       # full Cholesky (default) vs diagonal covariance
    --state-dependent-cov        # state-conditioned covariance head (default off)
    --mi-coef 0.01               # stratified MC component mutual information I(Z; A | s) bonus
    --weight-ent-coef 0.01       # mixture-weight entropy H(Z | s) bonus to prevent weight collapse
    --torch-num-threads 1        # limit per-process CPU threads for parallel workers

Disable normalization if you need an unnormalized ablation:

    python train.py --env-id Pendulum-v1 --no-normalize-obs --no-normalize-reward

TensorBoard logs are written to `runs/`.

## Evaluate

    python eval.py --checkpoint runs/<run-name>/mixppo.pt --episodes 10

Deterministic evaluation uses the highest-weight component mean mapped through the tanh+affine transform:

    python eval.py --checkpoint runs/<run-name>/mixppo.pt --deterministic

## Test

    pytest -q

## Benchmark (multi-seed, multi-worker K & ablation comparison)

Multi-worker CPU execution (`--no-cuda --workers 6 --torch-num-threads 1`) is recommended on multi-core machines and Colab instances because small 64-unit MLPs run faster per worker on CPU without per-step CUDA synchronization overhead:

    python scripts/run_k_benchmark.py \
      --env-id HalfCheetah-v5 --ks 1 2 4 8 --seeds 1 2 3 \
      --total-timesteps 1000000 --num-envs 4 --num-steps 512 \
      --num-minibatches 32 --update-epochs 10 --eval-episodes 5 \
      --no-cuda --workers 6 --torch-num-threads 1 \
      --tag halfcheetah-k1248 --output-dir benchmarks --resume

Writes per-run metrics, logs, and `summary.json` (including `gmm_final_mean`) under `benchmarks/`.

## Google Colab (zero local setup)

Launch [`notebooks/mixppo_colab_benchmark.ipynb`](notebooks/mixppo_colab_benchmark.ipynb) directly in Google Colab with the badge at the top of this README. The foreground queue cell persists all results to Google Drive (`--resume`) and supports `AUTO_DISCONNECT = True` (`google.colab.runtime.unassign()`) to stop Compute Units billing automatically when finished.

## Current design choices

- Full covariance is state-independent by default, with one Cholesky factor per mixture component (`--cov-type diag` and `--state-dependent-cov` are available as ablation flags).
- Initial component scale defaults to 0.5 in normalized action coordinates.
- Exact GMM entropy is not approximated by the weighted sum of component entropies. No entropy bonus is enabled by default; optional principled `--weight-ent-coef` and `--mi-coef` ablations are opt-in.
- The implementation expects finite, non-degenerate continuous Box action bounds.
- Gymnasium vector environments use explicit `SAME_STEP` autoreset semantics so a reset-only transition is never inserted into the rollout.

## Project layout

    mixppo/
      diagnostics.py
      distributions.py
      networks.py
      buffer.py
      ppo.py
      env_factory.py
    notebooks/
      mixppo_colab_benchmark.ipynb
    scripts/
      run_k_benchmark.py
    tests/
    docs/
      algorithm_notes.md
      mixppo-multienv-ablations-report.md
    train.py
    eval.py

The original `ppo_continuous_action_multivar_gmm_inkl_ratio.py` remains as the historical reference implementation.
