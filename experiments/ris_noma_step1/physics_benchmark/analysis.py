"""All-case reporting and paired bootstrap over complete layout clusters."""
from pathlib import Path
import numpy as np
from physics_select.analysis import aggregate
from .engine import frozen_search
from .io import identity, load

METRICS = ("pass_rate", "mean_gated_bob_rate", "mean_rate_passed", "mean_bob_rate_all")


def quantiles(values):
    values = np.asarray(values, float)
    good = values[np.isfinite(values)]
    return np.quantile(good, [.025, .975]).tolist() if len(good) else None


def estimates(sums):
    # Ratios duoc tinh sau khi gom cum; khong lay trung binh cac pass-only mean.
    n, passed, gated, rate_passed, rate_all = sums.T
    conditional = np.divide(rate_passed, passed, out=np.full_like(rate_passed, np.nan), where=passed > 0)
    return {"pass_rate": passed / n, "mean_gated_bob_rate": gated / n,
            "mean_rate_passed": conditional, "mean_bob_rate_all": rate_all / n}


def population(rows, manifest, name):
    p = manifest["plan"]
    lids = sorted({r["layout_id"] for r in rows})
    rng = np.random.default_rng(np.random.SeedSequence([manifest["root_seed"], p["streams"]["bootstrap"]]))
    indices = rng.integers(0, len(lids), size=(p["bootstrap_repetitions"], len(lids)))
    methods, draws, points = [], {}, {}
    for method in p["methods"]:
        selected = [r for r in rows if r["method"] == method]
        if {r["layout_id"] for r in selected} != set(lids):
            raise ValueError("Every method must cover every layout")
        point = aggregate(selected)
        blocks = []
        for lid in lids:
            block = [r for r in selected if r["layout_id"] == lid]
            blocks.append([len(block), sum(r["passed"] for r in block),
                           sum(r["gated_bob_rate"] for r in block),
                           sum(r["bob_rate"] for r in block if r["passed"]), sum(r["bob_rate"] for r in block)])
        sufficient = np.asarray(blocks, float)
        boot = estimates(sufficient[indices].sum(1))
        times = np.asarray([r["allocation_seconds"] for r in selected])
        result = {"population": name, "method": method, "layout_clusters": len(lids), **point,
                  "bootstrap_95_percentile": {key: quantiles(boot[key]) for key in METRICS},
                  "bootstrap_zero_pass_repetitions": int(np.isnan(boot["mean_rate_passed"]).sum()),
                  "mean_instrumented_allocation_seconds": float(times.mean()),
                  "median_instrumented_allocation_seconds": float(np.median(times)),
                  "p95_instrumented_allocation_seconds": float(np.quantile(times, .95))}
        methods.append(result); draws[method] = boot; points[method] = point
    contrasts = []
    for first, second in p["paired_contrasts"]:
        a, b = points[first], points[second]
        ratio = a["mean_gated_bob_rate"] / b["mean_gated_bob_rate"] if b["mean_gated_bob_rate"] > 0 else None
        den = draws[second]["mean_gated_bob_rate"]
        boot_ratio = np.divide(draws[first]["mean_gated_bob_rate"], den,
                               out=np.full_like(den, np.nan), where=den > 0)
        contrasts.append({"population": name, "first": first, "second": second, "layout_clusters": len(lids),
            "pass_rate_difference": a["pass_rate"] - b["pass_rate"],
            "pass_rate_difference_ci95": quantiles(draws[first]["pass_rate"] - draws[second]["pass_rate"]),
            "gated_rate_difference": a["mean_gated_bob_rate"] - b["mean_gated_bob_rate"],
            "gated_rate_difference_ci95": quantiles(draws[first]["mean_gated_bob_rate"] - draws[second]["mean_gated_bob_rate"]),
            "gated_rate_ratio": ratio, "gated_rate_ratio_ci95": quantiles(boot_ratio),
            "scope": "Paired pointwise percentile layout bootstrap; not a simultaneous hypothesis-test or global-optimality guarantee."})
    return {"name": name, "layout_clusters": len(lids), "unique_scenarios": len({r["scenario_id"] for r in rows}),
            "methods": methods, "paired_contrasts": contrasts}


def audit_rows(manifest, output):
    root, sig = Path(output), manifest["manifest_sha256"]
    rows = []
    for job in manifest["groups"]:
        frozen, _ = frozen_search(manifest, output, job)
        value = load(root / "audit" / (job["id"] + ".json"), sig)
        if (value["search_freeze_sha256"] != frozen["search_freeze_sha256"]
                or value["protocol_sha256"] != manifest["protocol"]["protocol_sha256"]):
            raise ValueError("Final audit is bound to another frozen proposal family")
        rows.extend({**r, "layout_id": job["layout_id"], "n_public": job["n_public"], "regime": job["regime"]}
                    for r in value["rows"])
    return rows


def summarize(manifest, output):
    p, sig = manifest["plan"], manifest["manifest_sha256"]
    rows = audit_rows(manifest, output)
    if len(rows) != manifest["counts"]["audit_assessments"]:
        raise ValueError("Final assessment count differs from the predeclared plan")
    by_regime = [population([r for r in rows if r["regime"] == regime], manifest, regime)
                 for regime in ("seen_k", "unseen_k")]
    by_k = [population([r for r in rows if r["n_public"] == k], manifest, f"K={k}") for k in p["public_counts"]]
    runs = calls = 0
    pairing = True
    for job in manifest["groups"]:
        _, record = frozen_search(manifest, output, job)
        for case in record["cases"]:
            psos = [r for r in case["rows"] if r["pso_seed"] is not None]
            runs += len(psos); calls += sum(r["objective_evaluations"] for r in psos)
            for seed in p["pso_seeds"]:
                paired = [r for r in psos if r["pso_seed"] == seed]
                pairing &= (len(paired) == 4 and len({r["paired_random_swarm_sha256"] for r in paired}) == 1
                            and len({identity(r["motion_entropy"]) for r in paired}) == 1)
    if (runs != manifest["counts"]["planned_pso_runs"] or calls != manifest["counts"]["planned_objective_evaluations"] or not pairing):
        raise ValueError("PSO pairing or evaluation budget differs from plan")
    return {"schema": "physics_benchmark_v1", "manifest_sha256": sig, "completed": True, "mode": p["mode"],
        "selection_protocol_sha256": manifest["protocol"]["protocol_sha256"],
        "selected_models": manifest["protocol"]["selected_models"], "full_budget": p["full_budget"], "short_budget": p["short_budget"],
        "counts": manifest["counts"], "by_regime": by_regime, "by_k": by_k,
        "new_pso_runs": runs, "objective_evaluations": calls, "same_base_random_swarm_and_motion_keys": bool(pairing),
        "new_training_runs": 0, "optimizer_steps": 0, "new_label_rows": 0,
        "test_used_for_selection": False, "audit_used_for_repair": False,
        "final_test_used": p["mode"] == "full", "reserved_test_generated": p["mode"] == "full",
        "normalizer_refitted_on_test": False, "configuration_frozen_before_audit": True,
        "bootstrap_scope": "Complete layout-cluster resampling; PSO seeds, K and power/DEP cases are not independent layout samples. Pointwise intervals.",
        "timing_scope": p["timing_policy"], "scope": p["scope"]}
