# 7M PFSP/League scaling and throughput decision

## Outcome

The six G2 lineages are configured to continue from roughly 1.5M to 7M
agent steps without quality-based early stopping. Training remains serial on
one RTX 4080, and every generation still uses a frozen six-lineage barrier so
one lineage cannot train against a partially updated population.

The measured runtime configuration is:

- 18 rollout workers, one PyTorch thread per worker;
- 3 ms central inference batch wait;
- `episode_seed_clustered` opponent batching;
- seven cached opponent models with a 512 MiB cache limit;
- no continuous system monitor during the long scale run;
- a checkpoint every 250K agent steps.

The exact frozen contract is in
`data/reports/league_training/scale_5m/contract.json`; the transition targets
are in `data/reports/league_training/scale_5m/schedule.json`.

The legacy `scale_5m` report and checkpoint directory names are intentionally
retained so the validated partial generation-003 run can resume without
copying or rewriting checkpoints. Artifact contents and report kinds identify
the current 7M schedule.

## League schedule

Each of the six seeds advances through nominal 2.5M, 3.5M, 4.5M, 5.5M, 6.5M,
and 7.0M targets. At the first five boundaries, the six new policies play the 15
unique pairings for 98 games each. Those 1,470 games only refresh PFSP
sampling weights at each boundary; they do not pass or fail a generation.

Opponent sampling is 70% hard-PFSP from the newest six policies, 20% uniform
from the immediately previous six policies, and 10% uniform from the original
1M roots. Checkpoints below 1M, random opponents, fixed bots, and the current
policy have zero training weight.

Quality gates, archive-forgetting audits, intermediate gauntlets, plateau
stopping, and zero-truncation stopping are disabled for this scale-only run.
Training and evaluation truncations are counted in reports but do not stop the
queue. Finite metrics, legal-action integrity, checkpoint hashes,
resumability, complete evaluation accounting, and the all-six generation
barrier remain enabled.

## Throughput evidence

All speed profiles used the same frozen G2 learner and its 18-opponent scale
manifest. Profiling changed the learner only in memory and verified that the
source checkpoint stayed byte-identical.

| Configuration | Steady agent steps/s | Result |
| --- | ---: | --- |
| 7 workers / 2 threads / 3 ms | 128.29 | prior scale starting point |
| 10 workers / 1 thread / 3 ms | 157.37 | faster |
| 14 workers / 1 thread / 3 ms | 180.21 | faster |
| 18 workers / 1 thread / 3 ms | 186.61 | adopted screen winner |
| 20 workers / 1 thread / 3 ms | 178.69 | CPU oversubscription |

The adopted short-screen result is 45.5% faster than the original 7-worker
starting point. A separate 50K comparison measured 229.08 steps/s at 3 ms and
225.61 steps/s at 5 ms, so 3 ms was retained. Absolute throughput varies with
episode and opponent mix; these numbers support a runtime decision rather
than a universal hardware benchmark.

The full parameter finiteness scan was also moved from every PPO minibatch to
once at the end of each PPO update. Per-minibatch loss and gradient checks are
unchanged, and a regression test proves an injected infinite model parameter
is still rejected before `update()` returns. On the matched short profile,
parameter validation fell from 0.896 seconds to 0.053 seconds across five
steady updates.

## Resource safety

The monitored 18-worker run reached 28.62 GB RAM and 12.94 GiB GPU memory.
There was no page-in/page-out activity, GPU hardware throttling, or failed
safety condition; GPU utilization P95 was 82%. Because host-memory headroom
is limited, the match UI and other large model processes should remain closed
during the 7M run.

When the 7M runtime was frozen, this Windows environment had no working Triton
package, so `torch.compile`/Inductor was not part of that historical run.
Earlier network, precision, CUDA Graph, and synchronous-overlap candidates
remain rejected by their existing evidence. The later isolated compiler
follow-up below does not rewrite the completed 7M runtime contract.

The compact machine-readable evidence is
`data/reports/league_training/scale_5m/performance_summary.json`. Raw profiler
reports are local high-volume artifacts and are ignored by Git.

## Compiled central inference follow-up (2026-08-11)

The earlier Windows/Triton blocker has now been reopened with the optional
community `triton-windows==3.7.1.post27` package in an isolated `.venv`. The
base Anaconda environment remains unchanged. PyTorch 2.13/CUDA 13 can compile
the v4.1 rollout-only forward path when Python starts in UTF-8 mode.

The implementation deliberately compiles only trusted, no-gradient central
rollout inference. PPO learner forward/backward remains eager, the public
validated `forward_step` remains unchanged, and compiled callables are not
serialized. A checkpoint produced by the compiled run was loaded successfully
in the original no-Triton environment with no compiled runtime attributes.

All current and frozen opponent models share one unbound dynamic graph. This
avoids compiling once per seed/checkpoint. The first rollout pays about 104.5
seconds of lazy capture and compilation; later opponent switches do not
recompile. Fixed-batch probes were numerically close to eager execution at
`rtol=1e-4, atol=1e-5`, with maximum absolute differences below `2.9e-5`.

Matched 18-worker, one-thread, 3 ms profiles from the same frozen 7M
checkpoint measured:

| Runtime | Steady agent steps/s | Rollout seconds | Update seconds |
| --- | ---: | ---: | ---: |
| Eager | 178.56 | 114.91 | 38.26 |
| Compiled central inference | 320.34 | 48.20 | 37.44 |

The steady pipeline improvement is 79.4%. A separate 50K invocation through
the real `scripts.train_ppo` CLI measured 318.77 steady steps/s after removing
the first compile update, completed 50,207 steps and 18 PPO updates, and
reported zero truncations, illegal actions, or action-mask mismatches. Because
the cold start is included, its short-run overall average was only 195.05
steps/s; million-step and longer runs amortize the startup.

The compiled wait screens measured 299.36 steps/s at 2 ms and 303.82 at 4 ms,
so the existing 3 ms batch wait remains adopted. Install the optional toolchain
inside an isolated environment with
`python -m pip install --no-deps triton-windows==3.7.1.post27`, then launch
compiled training with Python UTF-8 mode and `--compile-central-inference`.
League-generated child commands add `-X utf8` automatically when the flag is
enabled.

The compact evidence is
`data/reports/training_speed/stage_2_6_b_compile_002_summary.json`. The Windows
Triton package is community-maintained, so eager remains the portable default
and compiled training is an explicit runtime opt-in.
