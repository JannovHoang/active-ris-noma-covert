# Updated-physics final benchmark

This experiment consumes the authenticated step-5 model/delta/budget protocol.
It compares Full PSO, random short PSO, direct GNN, direct pooled MLP, GNN-guided
short PSO and MLP-guided short PSO. Neural weights and the train-only z-score
normalizer stay fixed. No test outcome selects, repairs or filters an allocation.

The final plan uses 40 reserved layouts (22000-22039), K=2 through 6, eight
Latin-hypercube power/DEP cases per layout/K and three paired PSO seeds.
K=2-5 and the untrained K=6 are reported separately. One search bank supplies
features and a fixed SIC order. Every candidate is frozen globally before an
independent fading audit. Full covariance, scenario-dependent mb/s intervals,
mean RF/gain limits and the existing SIC/QoS/outage/DEP checks are retained.

Fading confidence bounds use a union over all groups and the full planned
candidate family. Pointwise percentile intervals resample entire layout
clusters, preserving dependence among K, power/DEP cases and PSO seeds.
Pass-only, unconditional and zero-on-failure rates are separate metrics.
Instrumented wall times exclude bank generation, model loading, audit and I/O;
parallel-run measurements must not be presented as isolated deployment latency.
Mean RF constraints are research assumptions, not measured peak/DC certificates.

Use the existing CPU NumPy/SciPy/PyTorch/filelock/matplotlib environment:

```text
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --plan --repo .
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --check --repo . --workers 2
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --run --repo . --workers 2
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --verify --repo .
python experiments/ris_noma_step1/physics_benchmark/run_step6.py --replay --repo .
```

Check mode uses diagnostic layouts 24000-24001, K=2/6, smaller banks and smaller
PSO budgets. It never generates the reserved final layouts. Explicitly pass
`--output results/physics_benchmark/check` when verifying/replaying check mode.
Its pass rate is a diagnostic, not a model-quality estimate. Full output is
under `results/physics_benchmark/full`; interrupted runs reuse authenticated
completed groups. Keep that output intact when resuming.

The full plan contains 1,600 scenarios, 19,200 PSO runs, 10,800,000 objective
evaluations and 22,400 final assessments. Direct methods have one output per
scenario; each PSO method has three outputs per scenario. New layout clusters,
not row counts or fading realizations, are the units for generalization
uncertainty. A failing proposal remains in every relevant denominator.

JSON/CSV tables, failure counts, paired contrasts and PNG/PDF plots are exported.
Verification recomputes all saved decisions, Gamma values from paired moments,
neural predictions and frozen RNG/budget identities. Replay regenerates two
predeclared audit streams; it is not a fresh independent acceptance test.
