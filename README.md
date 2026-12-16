# Multiuser Active RIS–NOMA Covert Communication

Research code and saved simulator experiments for power allocation with one covert receiver, multiple public receivers and an active RIS. The objective is Bob's mean supported rate, subject to Willie's detection-error requirement, public-user mean-rate constraints, Bob's complete SIC-chain outage constraint and the declared power/gain limits.

The current study is the **updated-physics six-method benchmark** in [`physics_benchmark`](experiments/ris_noma_step1/physics_benchmark/README.md). It integrates full paired covariance, scenario-dependent allocation bounds, new PSO labels, newly trained GNN/MLP models and validation-selected deployment settings. The earlier `step7h` benchmark remains an archived reference with its own inputs, models and results.

## Model and experimental scope

- Alice, Bob and Willie have one antenna. Direct Alice–receiver paths are blocked; signals pass through a 32-element active RIS.
- Each hop uses Rician block fading with `K_R = 1` in linear units (0 dB). The hardware-distortion coefficient is `kappa = 0.1`.
- The RIS is a ULA at 3.5 GHz with half-wavelength spacing. Its prescribed per-block phase rule aligns the signal components at Bob, using ideal instantaneous Alice–RIS/Bob CSI. Power allocation uses statistical inputs and is fixed over the fading bank of an operating case.
- The inherited **scalar amplified RIS-noise model** is retained. SIC cancellation is ideal after successful decoding; required decoding steps and Bob's joint-chain outage are still checked.
- Willie uses a power-threshold detector in the long-observation limit. Gamma moment matching accelerates search; independent empirical CDFs and statistical bounds assess returned allocations. Full covariance corrects the second moment, but does not make the Gamma distribution exact.
- The reference path-loss gain is normalized (`beta0 = 1`). This is a simulator study, not a calibrated field link budget or a measured hardware demonstration.

The updated research profile imposes Alice mean H1 RF power at most **10 W**, RIS mean H1 RF power at most **1 W**, and per-element power gain `rho^2 <= 1000`. These are mean RF/gain assumptions, not peak/DC equipment specifications. The search/head domains intersect the retained design intervals with the derived Bob-share and RF/gain bounds. A valid interval/simplex output does not by itself guarantee DEP, public QoS or Bob outage feasibility.

## Data, learning and frozen evaluation

A base layout fixes Bob/Willie positions and a nested list of public-user positions. Increasing K retains the existing positions and adds users. An operating case is `(base layout, K, total power, required DEP)`.

- Train: **64 base layouts**, IDs 20000–20063; validation: **16 separate base layouts**, IDs 21000–21015. Both use K = 2, 3, 4, 5.
- Each layout supplies eight randomized Latin-hypercube power/DEP pairs, shared across K. Sampling is uniform within strata in **dBm**, over 30–40 dBm, and in required DEP over 0.75–0.95. Receiver positions are uniform within the declared rectangles in the geometry configuration.
- The planned corpus has **2,560 operating cases**. Selection retained **2,516 PSO labels**: 2,008 train and 508 validation labels. The 44 missing labels remain explicit; they are not replaced by zero targets. All selected labels passed their independent audit; coverage over all planned cases is 98.28125%.
- The z-score normalizer is fitted on all **2,048 train inputs**, including inputs without labels, then reused on validation/test. Supervised loss uses available labels only; physical evaluation retains all planned cases.
- Search, selection and audit use separate fading streams: 10,000 / 100,000 / 100,000 samples per layout/K group during label generation. The final benchmark uses independent search and audit banks of 10,000 and 100,000 samples.

The GNN is a custom residual mean-aggregation **MPNN**, with two message-passing layers, hidden width 32 and **24,387 parameters**. The pooled pointwise MLP has **24,291 parameters** and supports variable K through shared node blocks and pooling. Both use 15 node features, 24 global features and scenario-dependent float64 output heads; the GNN also uses two SIC edge features. Neural weights use float32.

Training is supervised allocation regression against PSO references, not direct backpropagation through DEP/QoS/outage. Six fits (two architectures × seeds 7, 17, 27) ran for 200 epochs with CPU Adam. Physical validation selected one model per architecture, delta and the common short-search budget before test:

| Setting | Frozen choice |
|---|---|
| GNN | Training seed 7, epoch 150 |
| Pooled MLP | Training seed 7, best checkpoint at epoch 175 |
| Output adjustment | `delta = 0.005` for both models |
| Full / short PSO budget | 1,800 / 150 objective evaluations, including initialization |
| Final PSO replicate seeds | 101, 202, 303; every replicate is retained |

The final test uses **40 new base layouts**, IDs 22000–22039, K = 2–6 and eight cases per layout/K: **1,600 cases**. K = 6 is an untrained user count and is reported separately. The benchmark executed 19,200 PSO runs, 10.8 million objective evaluations and 3,200 direct predictions, followed by **22,400 audit assessments**. No test outcome selects checkpoints, delta, budget or repaired allocations.

## Results and interpretation

Pass percentages refer to the complete **physical assessment**, not agreement with test labels. A failed allocation stays in the denominator and contributes zero to the reported gated-rate metric. Rate conditional on passing is reported separately; gated rate equals pass fraction times conditional rate when at least one allocation passes. These metrics are not packet-level delivered goodput.

| Method | K = 2–5 pass (%) | Gated rate | K = 6 pass (%) | Gated rate |
|---|---:|---:|---:|---:|
| Full PSO | 99.3750 | 4.629450 | 97.5000 | 4.505828 |
| Random short PSO | 99.2188 | 4.551285 | 91.3542 | 3.668528 |
| Direct GNN | 99.0625 | 4.607291 | 92.1875 | 4.087586 |
| Direct pooled MLP | 99.2969 | 4.604775 | 92.1875 | 4.090226 |
| GNN + short PSO | 99.3750 | 4.612347 | 95.8333 | 4.236721 |
| MLP + short PSO | 99.3750 | 4.608932 | 95.8333 | 4.244052 |

Rates are in bit/s/Hz. The hybrids retain about 99.6% of Full PSO's gated rate for K = 2–5, and about 94% for K = 6. The 98% retention criterion used for validation budget selection is not a guarantee at unseen K. Both learned initializers improve short PSO over random initialization at the same budget; GNN does not consistently outperform pooled MLP.

All methods retain the layout-rule failures at layout 22030 for K = 5/6. No RF/domain violations occurred in the 22,400 assessments. Full PSO is a finite-budget numerical reference, not a global-optimality proof. Pointwise confidence intervals use 10,000 bootstrap resamples of whole layout clusters. Instrumented timings include an observer and parallel CPU contention; a 12-fold reduction in objective calls is not a measured 12-fold deployment speedup. The final layouts have now been observed and must not be reused as an untouched test after test-driven method changes.

Start with these saved records:

- [Final report](results/physics_benchmark/full/report.md) and [PDF](results/physics_benchmark/full/benchmark.pdf).
- [Summary](results/physics_benchmark/full/summary.json), [regime table](results/physics_benchmark/full/by_regime.csv) and [per-K table](results/physics_benchmark/full/by_k.csv).
- [Checks](results/physics_benchmark/full/checks.json), [verification](results/physics_benchmark/full/verification.json) and [replay](results/physics_benchmark/full/replay.json).
- [Frozen selection protocol](results/physics_select/full/protocol.json).

## Source and saved artifacts

Paths below are relative to the repository root.

| Stage | Code | Main saved artifacts |
|---|---|---|
| Integrated physics and bounds | [physics_update](experiments/ris_noma_step1/physics_update/README.md) | `results/physics_update/step1/` |
| Development integration pilot | [physics_pilot](experiments/ris_noma_step1/physics_pilot/README.md) | `results/physics_pilot/full/` |
| New train/validation labels | [physics_data](experiments/ris_noma_step1/physics_data/README.md) | `datasets/physics_data/full/` |
| New GNN/MLP training | [physics_train](experiments/ris_noma_step1/physics_train/README.md) | `results/physics_train/full/` |
| Physical model/delta/budget selection | [physics_select](experiments/ris_noma_step1/physics_select/README.md) | `results/physics_select/full/` |
| Frozen six-method test | [physics_benchmark](experiments/ris_noma_step1/physics_benchmark/README.md) | `results/physics_benchmark/full/` |

Important implementation files include:

- [radio.py](experiments/ris_noma_step1/physics_update/radio.py): nominal/mean RF powers and scenario-dependent Bob/RIS intervals.
- [moments.py](experiments/ris_noma_step1/physics_update/moments.py): paired gain moments with full covariance.
- [evaluator.py](experiments/ris_noma_step1/physics_update/evaluator.py): search objective and independent physical assessment.
- [models.py](experiments/ris_noma_step1/physics_update/models.py): allocation networks and dynamic bounded heads.
- [fit.py](experiments/ris_noma_step1/physics_train/fit.py): regression training, Adam and checkpoints.
- [benchmark engine](experiments/ris_noma_step1/physics_benchmark/engine.py): method outputs, global allocation freeze and independent audit.

The updated packages authenticate numerical kernels in `results/step7h_development32/source_snapshot/step7h/frozen_runtime/ris_noma/`. Keep this dependency, datasets, weights, source manifests, protocols and receipt files intact. Reusing archived kernels does not mean reusing the old neural weights: the updated study trained new models.

Exploratory comparisons remain in `tools/covariance_audit/`, `tools/power_bounds/`, `tools/hybrid_bounds/` and `tools/rf_limits/`. Their pilot results and protocols differ from the final updated benchmark.

## Environment and commands

Run from the repository root in an activated Python environment. Python 3.12 and CPU execution are the reference setup; no PyG or CUDA is required. The recorded Windows run used Python 3.12.7, NumPy 2.5.4, SciPy 1.18.1 and PyTorch 2.15.0+cpu. Preserve the existing working environment when verifying that run. Supported dependency ranges are in [`requirements_step7h.txt`](experiments/ris_noma_step1/requirements_step7h.txt); ranges alone do not recreate an identical recorded environment.

For a separate environment, install the CPU PyTorch build and the declared dependencies, for example:

```bash
python -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/ris_noma_step1/requirements_step7h.txt
```

Inspect the authenticated inputs and planned workload without running PSO, training, generating final fading banks or reading final audit outcomes:

```bash
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --plan --repo .
```

In the original matching run environment and protected input tree, the completed saved run can be verified/replayed with:

```bash
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --verify --repo . --output results/physics_benchmark/full
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --replay --repo . --output results/physics_benchmark/full
```

Strict run identity includes dependency versions and the protected-file inventory. A fresh clone or a different environment can have a different identity even when its scientific inputs are intact. Do not edit manifests/checksums to force acceptance or rerun into the archived `full` directory. Verification/replay may refresh their verification receipts; retain the recorded artifacts as the reference.

To reproduce the allocation search and independent audit in the current environment, use a **fresh output directory** under `results/physics_benchmark/`:

```bash
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --run --repo . --output results/physics_benchmark/reproduced --workers 2
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --verify --repo . --output results/physics_benchmark/reproduced
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --replay --repo . --output results/physics_benchmark/reproduced
```

This is a substantial CPU experiment, not a quick documentation check. It repeats the already observed test design and does not create a new untouched holdout. After interruption, rerun the same command with the same configuration/output to reuse authenticated completed groups. Do not change a sealed run's source, settings or inputs in place.

A small diagnostic uses different layouts and smaller banks/budgets:

```bash
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --check --repo . --output results/physics_benchmark/check --workers 2
```

It is a protocol diagnostic, not an estimate of final model quality. Earlier label/training stages have their own entry points documented in the stage READMEs. They do not need to be repeated to inspect the saved benchmark.

## Archived step7h reference

The earlier study remains in `results/step7h_development32/` and `results/step7h_test40/`, with 32 training layouts, its own selected models and test layouts 5000–5039. Its numbers and replicate policy must not be mixed with the updated-physics results above. Keep both directories complete to verify that archive.

The comment-aware checker invokes the preserved original checks:

```bash
python experiments/ris_noma_step1/verify_source_comments.py --reference results/step7h_development32 --check
python experiments/ris_noma_step1/verify_source_comments.py --reference results/step7h_test40 --check
```

Its original runner and sealed protocol remain available for historical reproduction. Source snapshots identify the kernels associated with each study; they should not be edited to make a changed algorithm look like the original experiment.

## Further development

Develop changes on a separate branch. A new algorithm, physical model or test-driven model choice needs its own plan, output and evaluation policy. Retain the saved benchmark and declare fresh test layouts before evaluating a revised method. The next documentation stage aligns the paper/thesis with the updated equations, bounds, model-selection procedure and results.

The inherited active-RIS model is described by P. Chen et al., *Active RIS-NOMA-Aided Covert Communication With Hardware Impairments*, IEEE Wireless Communications Letters, 2023.
