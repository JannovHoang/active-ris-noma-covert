# Bob power bounds in PSO

This development pilot compares the original Bob-power interval with necessary
upper bounds derived from the public users' mean-rate requirements. It uses four
fresh layouts, K=2..6, three PSO seeds and budgets of 150 and 1800 evaluations.

The three search domains are `legacy`, `qos_bound` and `search_bound`. Every
domain uses the full-covariance Gamma evaluator. The physical audit retains the
original public QoS of 0.20 bit/s/Hz, empirical DEP/DKW and the saved QoS/outage
confidence checks. The 0.21 requirement is a search margin only.

Install this directory at `tools/power_bounds`, beside the existing
`tools/covariance_audit`. The saved development data and frozen runtime must be
present at `results/step7h_development32`. Run from the repository root using the
same NumPy/SciPy environment as the existing covariance comparison:

```powershell
python tools/power_bounds/compare_bounds.py --check
python tools/power_bounds/test_bounds.py -v
python tools/power_bounds/compare_bounds.py --quick
python tools/power_bounds/compare_bounds.py --full
```

The full comparison executes 360 PSO runs and 351000 objective evaluations.
The default output is `results/power_bounds`; quick output is separate.
All searches are frozen before fresh audit banks are generated. Cached groups
are reused only when their receipts, code, plan and environment match.

The normalized initial swarms and random streams match across domains. Physical
initial allocations differ when a cap changes the mapping. Nonbinding controls
must reproduce the entire trajectory and final allocation exactly.

`reference/` contains the completed reference run, not a user's local run.
`huong_dan.txt` gives the full Vietnamese Windows and Git walkthrough. The
included PDF explains the bound and the measured results. Rebuilding a PDF with
`build_report.py` requires ReportLab and Matplotlib; running the pilot does not.

This pilot changes neither the original benchmark nor the neural models, uses
no final-test data and performs no training. A tighter necessary domain does
not guarantee a better result from PSO under a fixed evaluation budget.
