Covariance sensitivity analysis
===============================

Compares Gamma DEP with omitted and full covariance on fixed development
allocations and in paired PSO searches. The paired experiment uses identical
initial swarms, seeds and objective-call budgets; all proposals are frozen
before a fresh audit using the same physical and statistical checks.

Requirements: NumPy, SciPy and the authenticated results/step7h_development32
snapshot. Run from the repository root:

    python tools/covariance_audit/audit_covariance.py --check
    python tools/covariance_audit/audit_covariance.py --full
    python tools/covariance_audit/compare_pso.py --check
    python tools/covariance_audit/compare_pso.py --full

The fixed-allocation audit does not run PSO. The paired comparison runs 192
PSO searches with 187200 objective evaluations across K=2..5. Its plan is
pso_plan.json. Quick modes are available for integration checks.

Reference data are in results/ and pso_reference/. Scientific reports are in
output/pdf/. Report builders require Matplotlib, ReportLab and Pillow.
No training, final-test access or changes to archived experiments occur.
Results describe the evaluated development cases, not general equivalence.
