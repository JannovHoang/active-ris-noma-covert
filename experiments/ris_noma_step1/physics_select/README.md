# Physical development selection

This stage consumes the authenticated updated-physics label dataset and the
completed GNN/pooled-MLP training run. It never updates neural weights or labels.
The full protocol evaluates 36 saved checkpoint entries at deltas 0, 0.005 and
0.01 on all 512 validation inputs, including four inputs without PSO labels.

Candidates are frozen before model-selection fading. A global checkpoint/delta
is selected per architecture. Four predeclared validation layouts then compare
Full PSO with random/GNN/MLP short PSO at budgets 150, 300 and 450 using three
paired PSO seeds. The common short budget and both models are frozen before a
new audit bank is generated. Audit cannot repair or reselect the protocol.

All roles use the existing full-covariance Gamma model, empirical DEP/DKW,
bounded-rate Hoeffding and exact binomial outage bounds, plus unchanged
SIC/QoS/RF/domain checks. Statistical families include every planned case and
candidate, with separate alpha allocations for each role. Public-user IDs and
the search-input SIC order remain fixed. Mean RF limits are research assumptions,
not measured peak/DC hardware certificates.

Run from the repository root with the existing NumPy/SciPy/PyTorch/filelock CPU
environment:

```text
python experiments/ris_noma_step1/physics_select/run_step5.py --plan --repo .
python experiments/ris_noma_step1/physics_select/run_step5.py --check --repo . --workers 2
python experiments/ris_noma_step1/physics_select/run_step5.py --run --repo . --workers 2
python experiments/ris_noma_step1/physics_select/run_step5.py --verify --repo .
python experiments/ris_noma_step1/physics_select/run_step5.py --replay --repo .
```

Check mode uses a separate output and a small validation subset, smaller banks,
two checkpoint entries per architecture and one PSO seed. Explicit output paths
are required to verify/replay check mode. Full outputs belong under
`results/physics_select/full`. Rerunning an interrupted mode reuses completed,
authenticated groups; it does not silently overwrite a different experiment.

`protocol.json` is the frozen handoff to the future final benchmark. A failure
to meet the predeclared PSO retention criterion is reported explicitly. Direct
audit covers all validation cases; six-method calibration audit covers only the
fixed four-layout subset. Pass-only, unconditional and zero-on-failure gated
rates have separate fields. Development results are not the reserved new-layout
final test, which this stage neither generates nor reads.
