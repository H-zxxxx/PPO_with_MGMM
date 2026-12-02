# MixPPO

A modular research implementation of Proximal Policy Optimization (PPO) with a multivariate Gaussian mixture policy.

This refactor keeps the original experiment script intact and introduces a separate implementation under the mixppo package. The first goal is a clear, testable correctness baseline; distribution micro-optimizations and research regularizers can be added after profiling.

## What changed

- PPO uses the marginal mixture log probability, not only the probability of the sampled component.
- Full covariance matrices are represented by trainable Cholesky factors (scale_tril), avoiding repeated Cholesky decomposition.
- Distribution, Actor-Critic, rollout storage, PPO update logic, and training entry point are separated.
- Bounded Box actions use a Tanh + affine transformed distribution with the correct change-of-variables Jacobian.
- GAE distinguishes true termination from time-limit truncation and bootstraps from the final observation on truncation.
- The old internal-KL penalty is intentionally omitted until its objective and estimator are precisely specified. See docs/algorithm_notes.md.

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

TensorBoard logs are written to runs/.

## Test

    pytest -q

## Current design choices

- Full covariance is state-independent, with one Cholesky factor per mixture component.
- Initial component scale defaults to 0.5 in normalized action coordinates.
- Exact GMM entropy is not approximated by the weighted sum of component entropies. No entropy bonus is enabled in this baseline.
- The implementation expects finite, non-degenerate continuous Box action bounds.
- Gymnasium vector environments use explicit SAME_STEP autoreset semantics so a reset-only transition is never inserted into the rollout.

## Project layout

    mixppo/
      distributions.py
      networks.py
      buffer.py
      ppo.py
    tests/
      test_distributions.py
      test_gae.py
    docs/
      algorithm_notes.md
    train.py

The original ppo_continuous_action_multivar_gmm_inkl_ratio.py remains as the historical reference implementation.
