# 5M PFSP/League scaling and throughput decision

## Outcome

The six G2 lineages are configured to continue from roughly 1.5M to 5M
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

## League schedule

Each of the six seeds advances through nominal 2.5M, 3.5M, 4.5M, and 5.0M
targets. At the first three boundaries, the six new policies play the 15
unique pairings for 98 games each. Those 1,470 games only refresh PFSP
sampling weights; they do not pass or fail a generation.

Opponent sampling is 70% hard-PFSP from the newest six policies, 20% uniform
from the immediately previous six policies, and 10% uniform from the original
1M roots. Checkpoints below 1M, random opponents, fixed bots, and the current
policy have zero training weight.

Quality gates, archive-forgetting audits, intermediate gauntlets, and plateau
stopping are disabled for this scale-only run. Finite metrics, legal-action
integrity, abnormal-truncation checks, checkpoint hashes, resumability, and
the all-six generation barrier remain enabled.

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
during the 5M run.

PyTorch 2.13 with CUDA 13 is installed, but this Windows environment has no
working Triton package. `torch.compile`/Inductor therefore remains explicitly
unadopted. Earlier network, precision, CUDA Graph, and synchronous-overlap
candidates remain rejected by their existing evidence; this work does not
reopen them without a new toolchain or a new measured bottleneck.

The compact machine-readable evidence is
`data/reports/league_training/scale_5m/performance_summary.json`. Raw profiler
reports are local high-volume artifacts and are ignored by Git.
