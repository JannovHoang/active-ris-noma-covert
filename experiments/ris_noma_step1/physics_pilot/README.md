# Integrated physics development pilot

Development-only pilot built on the authenticated `physics_update` core from
commit `9a1e6e779f009c00ffd662da465d5354703fd630`. It preserves the archived
runtime, selected GNN/MLP weights, training normalizers and historical results.

## Fixed design

- Four new layouts (8400--8403), each at one declared 30/40 dBm and 0.75/0.95 DEP
  corner, with public counts K=2--6. Twenty scenario groups; three paired seeds.
  Corner and layout are confounded: this is integration coverage, not a factorial
  experiment for identifying independent power or DEP effects.
- Six primary methods: Full PSO (1800), random short PSO (150), archived MLP/GNN
  direct proposals, and their short-PSO warm starts (150). One network proposal
  replaces one particle in a 30-particle base swarm. The other 29 are shared.
- 240 physical PSO runs and 135,000 objective evaluations, including initialization.
  PSO coefficients and random initial velocity are inherited from the archive;
  only sweeps follow the declared budget. Full and short inertia schedules differ.
- Search 10,000, selection 100,000, audit 100,000 fading samples per group, on
  distinct streams. All 480 proposals are frozen before selection/audit: 360
  primary outcomes plus 120 unprojected calibrated neural controls.
- Family J=24 per group. Total alpha=0.05 is split across 20 groups and two
  independent assessment roles, giving alpha=0.00125 per group/role. The core
  applies its DKW, bounded-rate and binomial confidence checks inside each family.
- Selection picks the highest-selection-rate accepted Full-PSO proposal among its
  three seeds. Choices are frozen before audit. This exercises selection plumbing;
  no production training-label dataset is generated.

All primary methods use full-covariance Gamma, the original-QoS Bob cap and exact
mean-RF/gain s interval. The inherited nominal budget, phase/CSI, scalar RIS noise
and block-Rician channel are retained. The research profile remains Alice mean
RF <=10 W, RIS mean RF <=1 W and element power gain rho-squared <=1000.

Archived networks receive their original feature-bound values and train-fitted
normalizers. Their saved delta is applied, then explicit mb/s clipping and
proportional public rescaling adapt the proposal to the updated domain. Raw,
calibrated and projected outputs are recorded. This is a frozen-model baseline;
it is not a model trained on updated labels or an evaluation of newly trained
dynamic heads. Projection guarantees deterministic bounds, not DEP/QoS/outage.

## Run

Requires the existing NumPy/SciPy/CPU PyTorch environment, the installed sibling
`physics_update` package and the authenticated development archive. From repo root:

```text
python experiments/ris_noma_step1/physics_pilot/run_step2.py --plan --repo .
python experiments/ris_noma_step1/physics_pilot/run_step2.py --check --repo .
python experiments/ris_noma_step1/physics_pilot/run_step2.py --run --repo .
python experiments/ris_noma_step1/physics_pilot/run_step2.py --verify --repo .
```

The independent plumbing check uses layout 8499, separate streams, small banks,
one seed, four PSO runs and 150 physical objective evaluations. Its results are
not combined with the full pilot. Defaults are `results/physics_pilot/check` and
`results/physics_pilot/full`; `--output` selects another subfolder there.

Re-running the same `--run` resumes authenticated per-group caches. Changing
code, plan, protected inputs or dependency versions requires a fresh output
folder. Receipts reject damaged or mismatched caches rather than silently reuse
them. Verification recomputes pass flags, family constants, RF/domain checks,
frozen identities, seed pairing and summary tables without new channel banks or
physical PSO runs. All new text/JSON writes use LF; new package attributes apply
only inside this package. Historical core/output files are not reformatted.

Key outputs: `manifest.json`, `proposals.json`, `selection_freeze.json`, per-group
`search/`, `selection/`, `audit/`, `summary.json`, `checks.json`, `verification.json`
and `methods.csv`. JSON receipts have the `.json.sha256` suffix.

Rates are reported as both gated means over every trial (failed proposals count
zero) and conditional means over accepted trials. Pass rates and method tables
are descriptive: repeated seeds and K share four layouts. Conditional fading
bounds do not establish generalization over new layouts. Timings include packing,
observers and diagnostics, and are not deployment latency. No final-test data,
new normalizer fitting, training, optimizer steps, checkpoint selection or
post-audit proposal repair is performed. Completion does not require every
scenario to be feasible, and search failure does not prove physical infeasibility.
