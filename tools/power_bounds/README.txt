Bob-power bounds in PSO
=======================

Compares the legacy Bob-share interval with necessary upper bounds derived
from public mean-rate QoS. The three domains are legacy, qos_bound and
search_bound. All use full-covariance Gamma and the same independent audit.
Original audit QoS is 0.20 bit/s/Hz; 0.21 is a search target with margin.

Requirements: NumPy, SciPy, tools/covariance_audit and the authenticated
results/step7h_development32 snapshot. Run from the repository root:

    python tools/power_bounds/compare_bounds.py --check
    python tools/power_bounds/test_bounds.py -v
    python tools/power_bounds/compare_bounds.py --quick
    python tools/power_bounds/compare_bounds.py --full

The full experiment has four layouts, K=2..6, three seeds and budgets of
150/1800 evaluations: 360 PSO runs and 351000 objective calls. The plan is
bounds_plan.json; default output is results/power_bounds. Receipted caches
are reused only for matching code, plans, inputs and numerical environments.

reference/ contains the reference run. output/pdf/bounds_report.pdf records
the mathematical bound and measured results. Rebuilding it with
build_report.py additionally requires Matplotlib and ReportLab.

Normalized initial coordinates match across domains; physical initial
allocations can differ. No training or final-test data are used. A valid
necessary bound does not guarantee improved finite-budget PSO performance.
