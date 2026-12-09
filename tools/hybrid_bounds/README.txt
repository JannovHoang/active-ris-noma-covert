Frozen GNN/MLP-guided PSO with Bob-power bounds
==============================================

Compares six allocation methods with the legacy Bob-share interval and a
necessary upper bound derived from original public mean QoS of 0.20.
Both domains use full-covariance Gamma and a common independent audit.
Selected checkpoints, normalizers, graph definitions and head bounds are
frozen; the bounded domain applies an explicit allocation projection.

Requirements: NumPy, SciPy, CPU PyTorch, tools/power_bounds,
tools/covariance_audit and results/step7h_development32 with its six selected
checkpoints and authenticated snapshot. Run from the repository root:

    python tools/hybrid_bounds/compare_hybrid.py --check
    python tools/hybrid_bounds/test_hybrid.py -v
    python tools/hybrid_bounds/compare_hybrid.py --quick
    python tools/hybrid_bounds/compare_hybrid.py --full

The full experiment uses 12 fresh layouts, K=2..6, three paired seeds, six
methods and two domains: 1440 PSO searches, 810000 objective calls and 720
direct predictions. hybrid_plan.json declares the protocol. Default output
is results/hybrid_bounds; reference/ contains the reference run.

All proposals are frozen before audit; no audit-driven repair, fallback,
checkpoint selection or training is performed. Bootstrap resamples whole
layouts. Legacy describes the old interval, not a replay of the earlier
benchmark. output/pdf/ contains the scientific report and figures; building
them requires Matplotlib and ReportLab in addition to the runtime packages.
