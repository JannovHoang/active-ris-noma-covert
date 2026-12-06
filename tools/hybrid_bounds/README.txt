Frozen GNN/MLP-guided PSO with a public-QoS Bob-power bound

Install at tools/hybrid_bounds beside tools/power_bounds and
tools/covariance_audit. Existing development data, six selected checkpoints
and the authenticated physical snapshot remain at results/step7h_development32.
Run from the repository root using the existing NumPy/SciPy/PyTorch CPU venv:

python tools/hybrid_bounds/compare_hybrid.py --check
python tools/hybrid_bounds/test_hybrid.py -v
python tools/hybrid_bounds/compare_hybrid.py --quick
python tools/hybrid_bounds/compare_hybrid.py --full

The full development comparison has 12 fresh layouts and K=2..6, three
paired training/PSO seeds, six methods and two search domains. It runs
1440 PSO searches (810000 objective evaluations) and records 720 direct
prediction rows, giving 2160 physical audit rows and 1080 domain pairs.
Quick uses one layout and one replicate: 40 PSO searches, 22500 objective
evaluations, 20 direct rows and 60 audit rows.

Both domains use full-covariance Gamma. Legacy means the old mb interval
only, not an exact replay of the published six-method benchmark. The
new domain uses the necessary cap from original public QoS=0.20; search
margins, s bounds, scalar RIS noise and physical acceptance stay unchanged.

Network head bounds and graph features keep their trained definitions.
The existing selected delta correction is followed by an explicit cap
projection for the bounded domain. Raw/corrected/projected predictions
are saved. This does not guarantee physical feasibility. Hybrid inserts
one prediction plus 29 paired normalized random particles. Physical
initializations can differ when the cap changes the coordinate mapping.

All searches are frozen before fresh audit banks. The audit uses common
full-covariance Gamma, empirical DEP/DKW and saved QoS/outage confidence
checks. No audit-driven repair, fallback, checkpoint selection or training.
Bootstrap contrasts resample layouts, not the correlated K/seed rows.

reference/ contains the complete reference run, not a Windows user run.
huong_dan.txt gives the detailed Vietnamese installation and Git walkthrough.
The PDF and figures can be rebuilt by build_report.py using ReportLab and
Matplotlib; those packages are not needed to run the comparison.
