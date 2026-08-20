# PPO and critic diagnostics

Each `PPOTrainer.update` result now includes the following diagnostics. The
training CLI writes them into every update row and into `final_metrics`. They
are observations only: this change does not alter advantages, losses,
gradients, optimizer steps, or early stopping.

| Field | Definition | How to read it |
| --- | --- | --- |
| `explained_variance` | `1 - Var(return - value) / Var(return)` over trainable rollout transitions, using the critic values collected before the update. A constant return target is reported as `0.0` instead of NaN. | Near 1 means the critic explains rollout-return variation; near 0 means it is roughly no better than a constant predictor; negative means it is worse. Sparse terminal rewards can make individual updates noisy. |
| `value_loss` | Mean critic MSE reported by the existing PPO update. | Use with explained variance and return scale. A small MSE alone is not proof that the critic ranks states well. |
| `value_mean`, `value_std` | Mean and population standard deviation of pre-update critic predictions. | Shows whether the critic has collapsed to nearly one value or is changing scale. |
| `return_mean`, `return_std` | Mean and population standard deviation of the bootstrapped GAE return targets. | Provides the target scale needed to interpret value loss and explained variance. |
| `value_bias` | Mean `value - return`. | Positive means average overestimation; negative means average underestimation. |
| `advantage_raw_mean`, `advantage_raw_std`, `advantage_raw_min`, `advantage_raw_max` | GAE advantages before PPO normalization. | Exposes signal scale and outliers that normalization would otherwise hide. |
| `approx_kl` | Token-weighted mean of `(ratio - 1) - log(ratio)` across PPO minibatches and epochs. | Measures policy movement from the rollout policy. A spike is a warning, not a policy-strength score. |
| `clip_fraction` | Fraction of valid policy tokens whose probability ratio lies outside `1 +/- clip_ratio`, token-weighted across minibatches and epochs. | A sustained high value means much of the update is hitting PPO's policy clipping boundary. |
| `entropy` | Existing mean masked-action entropy. | Tracks exploration, but depends on the number and shape of legal actions. |
| `grad_norm` | Existing mean global gradient norm before clipping, averaged across optimizer minibatches. | Shows typical gradient scale. |
| `grad_norm_max` | Maximum pre-clipping global gradient norm in the update. | Exposes spikes hidden by the mean. |
| `grad_clip_fraction` | Fraction of optimizer minibatches whose pre-clipping norm exceeded `max_grad_norm`. | Shows how often gradient clipping was active. |

These metrics diagnose whether learning is numerically healthy; they do not
show that a policy became stronger. Strength still needs fixed anchors,
held-out matchups, confidence intervals, and safety checks. Compare trends
across multiple updates rather than treating one noisy rollout as a gate.

`grad_clip_fraction` is not a standalone PPO-failure gate. A strict
`max_grad_norm` can make clipping frequent while the actual policy movement
remains controlled. Treat frequent clipping as a review signal and diagnose it
together with sustained `approx_kl`, `clip_fraction`, critic explained
variance, and fixed-policy strength. The 2026-08-06 paired ablation kept the
existing `max_grad_norm=0.5` and `learning_rate=1e-4`: relaxing the norm reduced
clipping but increased KL without a screening-strength gain.

The G2 league run predates these fields. Its saved aggregate reports cannot
reconstruct minibatch KL, policy clip fraction, or gradient clipping frequency,
so the public G2 report deliberately marks them unavailable instead of
inventing values.
