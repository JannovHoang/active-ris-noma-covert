Mean-RF and gain-constrained PSO
===============================

Paired development experiment comparing the inherited s interval with the
exact interval allowed by mean-RF and element power-gain constraints. Both
variants use full-covariance Gamma and the public-QoS Bob-share bound. All
proposals use the same joint communication/RF audit.

The research profile is Alice mean RF <= 10 W, total RIS mean RF <= 1 W,
and rho^2 <= 1000 (30 dB power gain). These are simulation assumptions, not
device certification, instantaneous peak limits or total DC consumption.

Requirements: NumPy, SciPy, tools/power_bounds, tools/covariance_audit and
the authenticated results/step7h_development32 snapshot. From the repo root:

    python tools/rf_limits/compare_rf.py --check
    python tools/rf_limits/check_rf.py
    python tools/rf_limits/compare_rf.py --quick
    python tools/rf_limits/compare_rf.py --full
    python tools/rf_limits/check_rf.py --results results/rf_limits

rf_plan.json declares 8 fresh layouts, K=2..6, 3 seeds, 2 variants and budgets
150/1800: 480 PSO searches and 468000 objective calls. Default output is
results/rf_limits. Quick mode has its own audit stream and output folder.
All search results are frozen before independent audit. Matching receipted
caches can resume; changed code, plans, inputs or environments are rejected.

reference/ records the executed reference experiment and verification.
Pass rates require both communication statistics and RF/gain caps. Gated,
pass-only and unconditional proposal rates are reported separately.
No new training, final-test access or archived-data changes are performed.
