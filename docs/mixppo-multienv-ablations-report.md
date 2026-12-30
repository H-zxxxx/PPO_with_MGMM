# MixPPO Multi-Environment Benchmarks, Diagnostics & Ablation Report

**Branch:** `refactor/mixppo-colab-ablations`  
**Date:** 2026-12-30  
**Compute:** Google Colab L4 instance (12 CPU cores; 6 concurrent CPU workers with `--no-cuda --workers 6 --torch-num-threads 1` after profiling showed small 64-unit MLPs run ~1.6×–2.5× faster per worker on CPU than with per-step CUDA syncs)  
**Scope:** 42 training runs (~38.4M total environment steps) across 4 environments (`Pendulum-v1`, `HalfCheetah-v5`, `Hopper-v5`, `Walker2d-v5`), `K = 1 / 2 / 4 / 8` scaling, and 4 mechanism ablations.

---

## Executive Summary

1. **Weight collapse is the primary bottleneck of unregularized MixPPO.** Across every tested environment (`Pendulum-v1`, `HalfCheetah-v5`, `Hopper-v5`, `Walker2d-v5`), unregularized `K=4` collapses late in training to `effective_k ≈ 1.11–1.42` (`max_weight = 87.7%–96.7%`).
2. **Surviving components naturally separate in high-dimensional action spaces.** On all three MuJoCo tasks, component mutual information nearly saturates its theoretical upper bound $H(Z \mid s)$: $I(Z; A \mid s) / H(Z \mid s) \approx 90.5\%\text{–}99.3\%$. Thus the bottleneck is keeping mixture weights alive, not pushing means apart.
3. **Lightweight mixture-weight entropy regularization (`--weight-ent-coef 0.01`) is a clear win on `HalfCheetah-v5`.** At `K=4`, it raises eval return from **`5232 ± 930` to `5573 ± 170`** (+12.0% over `K=1`'s `4975 ± 1029`), cuts across-seed standard deviation by **5.5×** (`930 → 170`), raises `effective_k` (`1.11 → 1.59`) and `mutual_info` (`0.083 → 0.357`), and adds **zero wall-clock overhead** (`1683s` vs `1701s`). By contrast, direct Monte Carlo mutual-information regularization (`--mi-coef`) adds ~20% runtime overhead and hurts eval return on both `Pendulum-v1` and `HalfCheetah-v5`.
4. **Full Cholesky covariance outperforms diagonal covariance.** On `HalfCheetah-v5 (K=4)`, full covariance (`5232 ± 930` baseline; `5573 ± 170` with weight-ent) beats PMOE-style diagonal covariance (`4785 ± 151`) by **+447 (+9.3%)** at baseline for only +4.6% wall time (`1701s` vs `1625s`).
5. **Unbounded state-dependent full Cholesky (`--state-dependent-cov`) is numerically unstable.** Two of three seeds crashed mid-training (`returncode = 1`) and the lone surviving seed scored only `1434`. State-dependent covariance requires bounded off-diagonal parameterizations or diagonal-only scaling.
6. **Multi-environment generalization is strongly task-dependent.** Without regularization, `K=4` **doubles `K=1` eval return on `Hopper-v5`** (`2721 ± 300` vs `1351 ± 111`, **+101.5%**, 3/3 seeds strictly superior), edges ahead on `HalfCheetah-v5`, and **regresses sharply on `Walker2d-v5`** (`2184 ± 894` vs `5543 ± 234`, -60.6%) where stochastic switching across widely separated modes (`pair_dist = 2.63`) triggers balance-termination falls.
7. **PyTorch `MixtureSameFamily` + Cholesky is not a throughput bottleneck for $K \le 8$.** Scaling `K=1 → K=8` on `HalfCheetah-v5` increases wall time by only **+5.7%** (`1627s → 1720s`). Custom batched GMM samplers are unnecessary at this stage.

---

## 1. Experiment 1: `Pendulum-v1` Diagnostics (200k steps, 3 seeds)

Settings: `num_envs=4`, `num_steps=256`, `num_minibatches=8`, `update_epochs=10`, `eval_episodes=5` (stochastic).

| Config | Train last-20 | Eval Mean ± Std | `eff_k` (max 4) | `max_weight` | `min_weight` | `pair_dist` | `mutual_info` | `diag_scale` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `K=1` baseline | `-839.1 ± 5.6` | `-662.9 ± 92.4` | `1.00` | `1.000` | `1.0000` | `0.00` | `0.000` | `0.367` |
| `K=4` baseline | `-930.2 ± 107.1` | **`-523.9 ± 250.9`** | **`1.32`** | **`0.916`** | **`0.0027`** | `1.68` | `0.145` | `0.428` |
| `K=4 + mi 0.02` | `-924.4 ± 15.3` | `-750.7 ± 122.5` | `1.79` | `0.801` | `0.0110` | **`1.85`** | **`0.357`** | `0.400` |
| `K=4 + went 0.02` | **`-802.8 ± 136.6`** | **`-539.7 ± 188.5`** | **`2.19`** | **`0.667`** | **`0.0280`** | `1.57` | `0.335` | `0.390` |

**Findings:**
- Unregularized `K=4` collapses to `eff_k = 1.32` (`max_weight = 91.6%`, `min_weight = 0.27%`), explaining its high seed-to-seed variance (`Eval std = 250.9` vs `92.4` for `K=1`) and lower late training return (`-930.2` vs `-839.1`).
- `--weight-ent-coef 0.02` lifts `eff_k` to `2.19` (10× higher `min_weight`), achieves the **best training last-20 return (`-802.8`)**, and narrows eval variance without pushing component means away from the unimodal optimal torque.
- `--mi-coef 0.02` increases `mutual_info` 2.5× (`0.145 → 0.357`) and stretches `pair_dist` to `1.85`, which stabilizes training (`std = 15.3`) but over-separates modes on a 1D unimodal task (`Eval = -750.7`).

---

## 2. Experiment 2: `HalfCheetah-v5` K-Scaling (`K = 1, 2, 4, 8`, 1M steps, 3 seeds)

Settings: `num_envs=4`, `num_steps=512`, `num_minibatches=32`, `update_epochs=10`, `eval_episodes=5` (stochastic), full state-independent Cholesky covariance, no regularizer.

| K | Wall / run (s) | SPS | Train last-20 | Eval Mean ± Std | Per-Seed Eval | `eff_k` | `max_weight` | `pair_dist` | `mutual_info` | $I/H(Z)$ | `diag_scale` |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `1627 ± 9` | `618` | `5329 ± 708` | `4975 ± 1029` | `6390, 3976, 4559` | `1.00` | `1.000` | `0.00` | `0.000` | — | `0.183` |
| **2** | `1665 ± 7` | `604` | `5227 ± 209` | `4717 ± 356` | `4686, 5167, 4296` | `1.02` | `0.995` | `2.90` | `0.016` | `99.4%` | `0.214` |
| **4** | `1701 ± 26` | `592` | `5243 ± 675` | **`5232 ± 930`** | `4190, 6448, 5059` | `1.11` | `0.967` | `2.51` | `0.083` | `97.6%` | `0.206` |
| **8** | `1720 ± 6` | `584` | `4964 ± 434` | `4676 ± 598` | `5071, 5125, 3831` | `1.74` | `0.842` | `2.56` | `0.399` | `98.6%` | `0.302` |

**Findings:**
- **Throughput scales cleanly:** `K=1 → K=8` costs only +5.7% wall-clock time (`1627s → 1720s`).
- **Severe late-stage collapse without regularization:** `K=2` collapses to `eff_k = 1.02`, `K=4` to `eff_k = 1.11`. At `K=8`, higher exploration scale (`diag_scale = 0.302` vs `0.183–0.206`) indicates slower convergence within 1M steps.
- **Within-K correlation with component survival:** Across `K=8` seeds, return tracks `eff_k` monotonically: `seed 2` (`eff_k=2.48, MI=0.714 → Eval 5125`), `seed 1` (`eff_k=1.49, MI=0.316 → Eval 5071`), `seed 3` (`eff_k=1.25, MI=0.169 → Eval 3831`).

---

## 3. Experiment 3: `HalfCheetah-v5` Mechanism Ablations (`K = 4`, 1M steps, 3 seeds)

All ablations share the exact `HalfCheetah-v5` hyperparameters above and vary a single architectural or regularization lever relative to `K=4` baseline.

| Variant (`HalfCheetah-v5`) | Wall (s) | SPS | Train last-20 | **Eval Mean ± Std** | Per-Seed Eval | `eff_k` | `max_weight` | `pair_dist` | `mutual_info` | `diag_scale` |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `K=1` baseline (Full) | `1627 ± 9` | `618` | `5329 ± 708` | `4975 ± 1029` | `6390, 3976, 4559` | `1.00` | `1.000` | `0.00` | `0.000` | `0.183` |
| `K=4` baseline (Full) | `1701 ± 26` | `592` | `5243 ± 675` | `5232 ± 930` | `4190, 6448, 5059` | `1.11` | `0.967` | `2.51` | `0.083` | `0.206` |
| **`K=4 + weight-ent 0.01`** | **`1683 ± 8`** | **`598`** | **`5534 ± 335`** | **`5573 ± 170`** | **`5806, 5405, 5509`** | **`1.59`** | **`0.846`** | `2.23` | **`0.357`** | `0.213` |
| `K=4 + mi 0.01` | `2047 ± 18` | `491` | `4321 ± 769` | `4535 ± 638` | `4204, 3974, 5427` | `1.37` | `0.895` | `2.46` | `0.265` | `0.233` |
| `K=4` Diag (`--cov-type diag`) | `1625 ± 3` | `619` | `5150 ± 390` | `4785 ± 151` | `4934, 4843, 4579` | `1.11` | `0.966` | `2.43` | `0.086` | `0.222` |
| `K=4` State-Dep Full | `1262 ± 412` | `570` | `1191 ± 246` | `1434` *(1/3 ok)* | `rc=1, 1434, rc=1` | `1.37` | `0.897` | `1.58` | `0.264` | `0.383` |

**Findings:**
1. **`--weight-ent-coef 0.01` is the best configuration overall:** +598 eval return over `K=1` (+12.0%), +341 over `K=4` baseline (+6.5%), **5.5× lower eval std** (`170` vs `930`), zero runtime overhead, and higher emergent `mutual_info` (`0.357`) than explicit `--mi-coef 0.01` (`0.265`).
2. **Full Cholesky > Diagonal covariance:** `K=4` Full outperforms `K=4` Diag by **+447** at baseline (`5232` vs `4785`) and **+788** with weight-entropy regularization (`5573` vs `4785`), validating full covariance for correlated multi-joint locomotion.
3. **Unbounded state-dependent full Cholesky fails:** `seed 1` and `seed 3` exited with `returncode=1` mid-run and `seed 2` stagnated at `1434` (`diag_scale = 0.383`, `cond_entropy = -3.01`), indicating numerical/conditioning breakdown when an unconstrained linear head predicts full lower-triangular entries per state.

---

## 4. Experiment 4: Multi-Environment Generalization (`Hopper-v5` & `Walker2d-v5`, 1M steps, 3 seeds)

Unregularized `K=1` vs `K=4` (full state-independent covariance, `num_envs=4`, `num_steps=512`, `num_minibatches=32`, `update_epochs=10`, stochastic eval).

| Environment | K | Wall (s) | SPS | Train last-20 | **Eval Mean ± Std** | Per-Seed Eval | `eff_k` | `max_weight` | `pair_dist` | `mutual_info` | $I/H(Z)$ |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **Hopper-v5** | 1 | `1814 ± 26` | `557` | `1398 ± 198` | `1351 ± 111` | `1410, 1195, 1447` | `1.00` | `1.000` | `0.00` | `0.000` | — |
| **Hopper-v5** | 4 | `1819 ± 5` | `555` | **`1902 ± 174`** | **`2721 ± 300`** | **`2989, 2870, 2303`** | `1.42` | `0.877` | `1.74` | `0.268` | `90.5%` |
| **Walker2d-v5** | 1 | `1788 ± 8` | `562` | **`4883 ± 216`** | **`5543 ± 234`** | **`5213, 5716, 5702`** | `1.00` | `1.000` | `0.00` | `0.000` | — |
| **Walker2d-v5** | 4 | `1839 ± 11` | `546` | `2860 ± 504` | `2184 ± 894` | `2353, 1014, 3184` | `1.39` | `0.884` | `2.63` | `0.281` | `99.3%` |

**Findings:**
- **`Hopper-v5`: +101.5% eval gain for `K=4` (`2721` vs `1351`).** Every `K=4` seed beat every `K=1` seed by +850 to +1540 points, and per-seed eval again tracked `eff_k` monotonically (`seed 1: eff_k=1.63 → 2989`, `seed 2: eff_k=1.41 → 2870`, `seed 3: eff_k=1.21 → 2303`).
- **`Walker2d-v5`: -60.6% eval regression for unregularized `K=4` (`2184` vs `5543`).** On a balance-critical bipedal walker where a single bad step terminates the episode, switching stochastically between modes separated by `pair_dist = 2.63` (~11.6% non-dominant weight) causes frequent falls (note stochastic eval `2184` drops below even train last-20 `2860`, whereas `K=1` improves from `4883` to `5543`).

---

## 5. Theoretical Note: Relationship to PMOE (Ren et al., arXiv:2104.09122)

- **Shared goal:** Both PMOE and MixPPO replace unimodal Gaussian policies with GMM policies $\pi_\theta(a \mid s) = \sum_k w_k(s)\,\mathcal{N}(a; \mu_k(s), \Sigma_k)$.
- **Why MixPPO trains directly without discrete routing relaxations:** PPO differentiates the **marginal log-density** $\log \pi_\theta(a \mid s) = \operatorname{LogSumExp}_k(\log w_k(s) + \log p_k(a \mid s))$ at buffered actions $a$. Marginalization eliminates the discrete sampling step analytically, making the PPO surrogate smoothly differentiable w.r.t. logits, means, and Cholesky factors. By contrast, off-policy SAC requires pathwise gradients $\nabla_\theta Q(s, a(\theta))$ through sampled actions, where discrete component selection $k \sim \text{Categorical}(w)$ is non-differentiable and necessitates specialized estimators (or Gumbel-Softmax relaxations).
- **Where MixPPO differs empirically:** MixPPO parameterizes full Cholesky covariances (validated above to beat diagonal covariance on `HalfCheetah-v5`), and our MI estimator in `mixppo/diagnostics.py` applies exact Rao-Blackwellized marginalization over $k$ combined with `rsample()` over each continuous Gaussian component.

---

## 6. Recommended Next Steps

1. **Test `--weight-ent-coef` across `Hopper-v5`, `Walker2d-v5`, and `Ant-v5`** (sweeping `0.005 / 0.01`, plus deterministic vs. stochastic evaluation in `eval.py` to separate rollout instability from evaluation-time mode switching on `Walker2d-v5`).
2. **Stabilize state-dependent covariance** before further ablations: constrain off-diagonal entries (e.g., `tanh`-bounded correlation factors or bounded log-scales) and test `--cov-type diag --state-dependent-cov` first.
3. **Investigate `Walker2d-v5` mode-switching dynamics:** compare annealing mixture temperature / logit sharpening late in training or testing `K=2` vs `K=4` with `--eval-deterministic` recorded alongside stochastic eval in `scripts/run_k_benchmark.py`.
4. **Add 5-seed confirmation** for the winning `K=4 + weight-ent 0.01` recipe on `HalfCheetah-v5` and `Hopper-v5` before claiming publication-level statistical significance.
