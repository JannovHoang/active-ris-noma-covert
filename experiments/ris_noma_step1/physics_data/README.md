# Updated-physics PSO labels

Train/validation corpus generation on the authenticated integrated physics core
and pilot sources at commit `5667a93a2ec6a8d306492bc2f6fa0b7dab26c7d1`.
Existing source, archived models, old datasets and historical results are retained.

## Fixed design

- 64 new train layouts (20000--20063), 16 new validation layouts (21000--21015),
  K=2--5 and eight randomized Latin-hypercube power/DEP cases per layout/K.
  Power is 30--40 dBm and original DEP is 0.75--0.95. Cases are paired across K;
  layout is the sampling unit, not every seed or case independently.
- 2,560 scenarios: at most 2,048 train and 512 validation labels. Three cold PSO
  seeds (101,202,303), 1,800 evaluations including initialization: 7,680 real PSO
  runs and 13,824,000 objective evaluations. No archived neural prediction seeds
  the teacher. Original random initial velocities and PSO coefficients are kept.
- Search 10,000, selection 100,000 and audit 100,000 paired fading samples per
  layout/K group; separate deterministic role streams. A bank is shared across
  that group's eight power/DEP cases. Candidate allocations AND search-only graph
  features for every group are frozen before any selection bank is created.
- Selection family J=24; audit family J=8 (a fixed upper bound if labels are
  missing). Total alpha=.05 is divided among 320 groups and two assessment roles:
  .000078125 per group/role. The existing core supplies DKW, bounded-rate and
  binomial checks. Full covariance and original-QoS mb bounds are used throughout.
- Select the highest selection Bob rate among search-feasible, selection-passed
  seeds for the same case, with fixed seed/ID tie breaking. Freeze all choices
  before audit. Audit only the chosen labels, without replacing, filtering or
  repairing them. Missing selections remain null and are omitted from supervised
  loss indices; audit-failed selections remain in those indices and are reported.
- Reserved final layouts 22000--22039 and K=6 are metadata only in this step.
  No final bank/input/label is generated, and no old final-test sample is read.

The profile is the same research assumption as the integrated core: mean H1 RF
Alice <=10 W, RIS <=1 W and per-element power gain rho-squared <=1000, with the
inherited nominal budget, block-Rician channel, phase/CSI and scalar RIS noise.
These are not measured peak/DC device ratings. The original-QoS mb cap is
nonbinding for K=2--5 in this profile; it remains part of the core and will bind
automatically for K=6 evaluation. The s interval changes with each scenario.

## Learning exports

`graphs/train.json` and `graphs/validation.json` store true graph sizes, dynamic
float64 head bounds and original-user-ID allocation targets. They contain no
audit outcomes as features. `learning_index.json` lists every selected label,
including audit failures. The normalizer is fit on all train input graphs, even
those without a selected label; validation and audit never enter that fit.
`labels.json` is a separate audit/coverage ledger; do not supply its audit fields
to a neural model. This versioned outer dataset schema intentionally differs
from the audit-gated `physics_update.records.label_record` helper: label selection
here is frozen before audit, while allocation physics/target schema remains
`physics_update_v1`. The core is not modified.

Other outputs: manifest, frozen proposal/choice hashes, per-group search/selection/
audit files, dataset identity, summary, checks, coverage CSV and verification.
JSON and CSV use explicit LF, receipts check raw bytes and generated dataset
attributes preserve those bytes after Git checkout. Two concurrent writers to
one output are rejected by a lock outside the output folder.

## Run

Requires the existing NumPy/SciPy/CPU PyTorch/filelock environment, sibling
`physics_update` and `physics_pilot` sources and the complete development checkout
with its archived support modules. From the repository root:

```text
python experiments/ris_noma_step1/physics_data/run_step3.py --plan --repo .
python experiments/ris_noma_step1/physics_data/run_step3.py --check --repo . --workers 1
python experiments/ris_noma_step1/physics_data/run_step3.py --run --repo . --workers 2
python experiments/ris_noma_step1/physics_data/run_step3.py --verify --repo .
python experiments/ris_noma_step1/physics_data/run_step3.py --replay --repo .
```

Default outputs are `datasets/physics_data/check` and `datasets/physics_data/full`.
The separate check has two fresh layouts, K=2,5, two cases, two seeds, 600 PSO
evaluations, banks 2,048/50,000/50,000: 16 physical PSO runs/9,600 evaluations.
It is never combined with the production dataset. Completion checks protocol
consistency; it does not require every scenario or every label to pass audit.

Rerunning the same command resumes authenticated completed groups. Worker count
may change (1 or 2) without changing case/RNG identities. Changed code, protected
inputs or dependency versions require another output subfolder. Corrupt receipts
are rejected for inspection. Verification recomputes saved flags, selection,
coverage, exports and train-only normalization without new physical PSO/banks.
Replay regenerates two fixed audit groups using their original entropy and
compares numerical assessments; it is a reproducibility check, not fresh evidence.

No neural training, optimizer step, old checkpoint loading or final test occurs.
Labels are best-found PSO references, not proven global optima. Confidence bounds
are conditional on the simulator and fixed pools, not layout generalization or
hardware guarantees. Later training must evaluate all validation/test scenarios,
including cases for which this label generator found no teacher label.
