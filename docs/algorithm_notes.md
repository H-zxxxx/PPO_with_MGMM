# Algorithm notes and migration decisions

## 1. PPO uses the marginal GMM likelihood

For a mixture policy,

    pi(a | s) = sum_k w_k(s) N(a; mu_k(s), Sigma_k)

the PPO ratio is

    r(theta) = exp(log pi_new(a | s) - log pi_old(a | s)).

The log probability is evaluated with log-sum-exp over all components. The sampled component label is not part of the environment action and must not replace the marginal likelihood in the PPO ratio.

## 2. Cholesky factors

Each component owns a trainable lower-triangular factor L_k with positive diagonal:

    Sigma_k = L_k L_k^T.

The implementation passes L directly as PyTorch's scale_tril. This avoids constructing Sigma and asking MultivariateNormal to factorize it again. Covariance is state-independent in this baseline, matching the original experiment's design.

## 3. Bounded continuous actions

The policy samples an unconstrained mixture action u, then transforms it:

    a = bias + scale * tanh(u).

The transformed distribution computes density in action coordinates, including the Jacobian correction. The rollout stores exactly the bounded action sent to the environment.

This implementation requires finite, non-degenerate Box bounds. Environments with unbounded or fixed action dimensions need a dedicated action transform.

## 4. Why the old internal-KL term is not carried forward

The previous code formed, for a sample a from the mixture p,

    sum_j w_j [log p(a) - log p_j(a)].

Taking expectation under a ~ p gives

    sum_j w_j KL(p || p_j),

not the commonly intended component-to-mixture quantity

    sum_j w_j KL(p_j || p) = I(Z; A).

These objectives have different directions and meanings. In addition, the previous update divided this quantity by the PPO ratio. To correct an expectation under old-policy sampling to a new-policy expectation, the importance ratio is p_new / p_old and multiplies the sample contribution. Simply flipping that division is not sufficient: the target distribution and intended regularizer must first be specified.

The modular baseline omits this regularizer rather than preserving an ambiguous objective. A later research branch can add a separately named and tested objective, such as a Monte Carlo estimate of component mutual information.

## 5. Entropy

The old weighted component entropy,

    sum_k w_k H(p_k),

is conditional entropy H(A | Z), not the entropy H(A) of the mixture. Exact mixture entropy generally has no simple closed form. This baseline therefore does not report the component quantity as GMM entropy and does not enable an entropy bonus by default.

## 6. Termination versus truncation in GAE

The TD residual uses a bootstrap mask that is zero only for true termination:

    delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V(s_t).

The GAE recursion uses a trace mask that is zero at either termination or truncation, preventing the trace from crossing an auto-reset episode boundary. On time-limit truncation, V is evaluated on Gymnasium's final pre-reset observation.

## 7. Observation and reward normalization

Training defaults to CleanRL-style running observation normalization (with clipped
observations) and return normalization for rewards. Evaluation freezes the saved
`obs_rms` and does **not** normalize rewards, so reported returns stay in the
environment's native scale.

Disable with `--no-normalize-obs` / `--no-normalize-reward` when comparing against
an unnormalized ablation. Checkpoint payloads store `obs_rms` whenever observation
normalization was enabled.

## 8. Baseline versus T-MGMM / historical script

This package is a correctness baseline. It intentionally diverges from
`ppo_continuous_action_multivar_gmm_inkl_ratio.py` and from a paper-faithful
T-MGMM reproduction by omitting the ambiguous internal-KL term and the conditional
entropy surrogate. Do not claim numerical reproduction of the IEEE Access T-MGMM
results from this baseline alone. Reintroduce paper-specific regularizers on a
dedicated ablation branch with estimator unit tests.

## 9. Follow-up experiments

1. Verify K=1 against a single multivariate Gaussian policy.
2. Benchmark K=1/2/4/8/16 for wall-clock throughput and reward versus environment steps.
3. Compare PyTorch distributions against a custom batched implementation only after profiling.
4. Add a precisely defined internal regularizer as a separate ablation, with estimator tests.
5. Compare diagonal, low-rank, and full covariance as separate experimental configurations.
6. Make covariance state-conditioned once the state-independent baseline is stable.
