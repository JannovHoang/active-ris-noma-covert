# Integrated allocation physics

Opt-in implementation for the next experiment stage. Archived source, labels,
checkpoints and six-method results remain separate. Existing commands continue to
use their archived implementation; new experiments must import this package.

## Model

- Full paired covariance in both Willie Gamma variances, cached per fading bank.
  Gamma is still a moment approximation; empirical DEP/DKW audit is retained.
- Bob upper bound from original public mean QoS, intersected with the inherited
  design interval. Search QoS/DEP margins do not redefine the original constraints.
- Exact scenario-dependent `s` interval for H1 mean RF: Alice <= 10 W, RIS <= 1 W,
  element power gain `rho^2 <= 1000`. These are research assumptions, not measured
  peak/DC or saturation limits. Alice's 10 W cap is nonbinding in the current range.
- Original nominal budget, scalar RIS-noise model, Rician/block-fading channel,
  prescribed Bob phases, statistical allocation inputs and SIC rates are retained.
- ID-aware simplex decoder/inverse, one cached objective, independent sample audit.
- Two-layer 32-wide MPNN (24,387 parameters) and pooled MLP (24,291 parameters),
  unchanged trainable architecture with per-scenario float64 output intervals.
  Masking, permutation equivariance, versioned graph/label/checkpoint interfaces.
  Supervised allocation loss is retained; no DEP/QoS/outage gradients are added.

The output head guarantees its intervals and simplex, not communication feasibility.
Empty domains fail explicitly; a singleton interval is mapped as a constant.
The single-interval solver rejects profiles lacking its monotonicity certificate.

## Verification

Requires the repository's authenticated `results/step7h_development32` archive and
the existing NumPy, SciPy and CPU PyTorch environment. No dependency upgrade is
required. Run from the repository root, substituting the installed Python path:

```text
python experiments/ris_noma_step1/physics_update/run_step1.py --check --repo .
```

Outputs: `results/physics_update/step1/summary.json`, `checks.json`, `checks.log`,
`profile.json`, `package_hashes.json`. A changed package requires a new output
subfolder (`--output`). No PSO run, training/optimizer step, label dataset or new
checkpoint is produced. Archived weights are read only for forward compatibility
checks; one backward diagnostic verifies gradients without updating weights.

Checks include direct versus covariance-based variance, exact RF interval/grid
classification, active/nonbinding/empty bounds, SIC-to-ID roundtrips, independent
reassessment of 24 saved development proposals, and neural masks, permutation,
extreme logits, parameter counts and finite gradients. The two 100,000-sample
development banks reproduce existing audit streams; they are regression fixtures,
not fresh validation data. No final-test bank is read. Verification timings include
diagnostics and must not be reported as inference or PSO deployment latency.

`baseline.json` authenticates the archived runtime, inputs and selected weights
against commit `e45c9e42760377f07fd3fd5e43aa2fb87c4e9820` of
`JannovHoang/active-ris-noma-covert`; text hashes tolerate LF/CRLF only.
`regression.json` contains compact fixed development reference rows from that
commit's RF audit, including accepted and rejected proposals.

## Interfaces for the next stage

| Module | Entry points |
| --- | --- |
| `radio` | `allocation_domain`, `RadioState`, `rf_report` |
| `moments` | `PairedMoments`, `willie_gamma` |
| `allocations` | `decode`, `encode`, physical vector in original public-ID order |
| `evaluator` | `AllocationEvaluator`, `assess_allocation` |
| `graph` | `statistical_graph`, train-only `fit_normalizer`, `pack_graphs` |
| `models` | `AllocationNetwork`, `DynamicPowerHead`, `allocation_loss`, checkpoint metadata |
| `records` | Versioned, audit-associated label record interface |

`AllocationEvaluator(..., search=True).evaluate(z, xi)` accepts the **original**
DEP target and adds search margins once. Do not add them again at the call site.
`search=False` and `assess_allocation` use original requirements.

For a physical allocation, use `evaluate_allocation(y, xi)`. Audit recomputes sample
rates and outage through individual decoders and recalculates full-covariance
Gamma plus empirical DEP and confidence bounds. It does not trust search flags.
Future label selection must declare independent search/selection banks and the
finite proposal family before assessing it. Regression fixtures do not supply a
new statistical certificate or select a new model. Future training must fit the
updated normalizer on train data only and keep both model families comparable.

