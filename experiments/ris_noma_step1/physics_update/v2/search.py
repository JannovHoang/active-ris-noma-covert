"""Ghi nhận PSO đồng bộ mà không sửa vòng lặp đã lưu của thí nghiệm gốc."""
from time import perf_counter
import numpy as np

from ..allocations import decode, encode
from .scenario import P, PROFILE


def solve(evaluator, seed, budget, initial=None):
    e = evaluator
    if e.bank.role != "search" or seed not in P["evaluation_seeds"]:
        raise ValueError("Require search bank and a declared PSO seed")
    size = P["pso"]["swarm_size"]
    if budget not in [*P["short_budgets"], size * P["pso"]["sweeps"]] or budget % size:
        raise ValueError("Invalid PSO budget")
    kernel = e.rt.module("pso")
    settings = kernel.PSOSettings(**dict(P["pso"], sweeps=budget // size))
    lid, index = e.c["layout_id"], e.case["case_index"]

    def fields(role):
        return [P["root_seed"], lid, e.k, P["streams"][role], seed, index]

    t0 = perf_counter()
    # Chung bầy gốc và dãy cập nhật. Hai cách lai thay riêng hạt đầu.
    population = np.random.default_rng(fields("initial")).uniform(size=(size, e.k + 1))
    if initial is not None:
        population[0] = encode(initial, e.order, e.domain)
        np.testing.assert_allclose(decode(population[0], e.order, e.domain), initial, atol=2e-14, rtol=0)
    best, count, records = None, 0, []

    def observe(z):
        nonlocal best, count
        result = e.evaluate(z)
        if not all(result.metrics["physical"].values()):
            raise ArithmeticError("PSO left its physical domain")
        if kernel.better(result, best):
            best = result
        count += 1
        if count % size == 0:
            records.append(best)
        return result

    solved = kernel.optimize(observe, e.k + 1, settings, np.random.default_rng(fields("pso")),
                             initial_positions=population)
    seconds = perf_counter() - t0
    if solved.evaluations != count or count != budget or len(records) != settings.sweeps:
        raise ArithmeticError("Incorrect PSO evaluation count")
    trace = []
    for row, leader in zip(solved.history, records, strict=True):
        if (row["gbest_score"] != leader.score or row["gbest_feasible"] != leader.feasible
                or row["gbest_violation"] != leader.violation):
            raise AssertionError("Mismatch between PSO and recorded history")
        info = leader.metrics
        y = info["allocation"]
        values = dict(gbest_mb=y[0], gbest_s=y[-1], gbest_public_allocations=y[1:-1],
                      gbest_dep_min=info["dep_min"], gbest_lambda_opt_w=info["lambda_w"],
                      gbest_public_rates_sic=info["public_rates_sic"], gbest_bob_outage=info["bob_outage"])
        trace.append({**row, **{k: v if leader.feasible else None for k, v in values.items()}})
    allocation = decode(solved.position, e.order, e.domain)
    np.testing.assert_array_equal(allocation, solved.outcome.metrics["allocation"])
    if best.metrics["allocation"] != allocation.tolist():
        raise AssertionError("Terminal PSO allocation differs from the last sweep")
    return dict(profile=PROFILE, layout_id=lid, k=e.k, **e.case, seed=seed, budget=budget,
                initial_entropy=fields("initial"), update_entropy=fields("pso"),
                order=e.order.tolist(), allocation=allocation.tolist(), seconds_pso=seconds,
                search_feasible=bool(best.feasible), search_bob_rate=best.score,
                search_dep=best.metrics["dep_min"], search_target=best.metrics["dep_target"],
                search_qos=best.metrics["qos_target"], search_samples=e.c["n_fading"],
                search_entropy=e.bank.key, history=trace)


def choose_label(candidate, selection):
    """Một ứng viên duy nhất. Không chạy bù và không dùng bước kiểm định để sửa nhãn."""
    if candidate["seed"] != P["label_seed"] or candidate["budget"] != 1800:
        raise ValueError("Use exactly one full PSO run with seed 101 for labels")
    for key in ("profile", "layout_id", "k", "case_index", "power_dbm", "xi", "order", "allocation"):
        if selection[key] != candidate[key]:
            raise ValueError(f"Selection mismatch in {key}")
    if selection["role"] != "selection" or selection["entropy"] == candidate["search_entropy"]:
        raise ValueError("Use independent samples for label selection")
    if not candidate["search_feasible"]:
        return None, "search_infeasible"
    if not selection["passed"]:
        return None, "selection_failed:" + ",".join(selection["failed"])
    return candidate["allocation"].copy(), None


def by_k(rows):
    """Tách từng phương pháp và K. Chỉ tính tốc độ trên các lượt đạt."""
    groups = {}
    for row in rows:
        if type(row["passed"]) is not bool or not np.isfinite(row["bob_rate"]):
            raise ValueError("A technical error cannot count as a physical failure")
        groups.setdefault((row["k"], row["method"]), []).append(row)
    result = []
    for (k, method), group in sorted(groups.items()):
        rates = [r["bob_rate"] for r in group if r["passed"]]
        result.append(dict(k=k, method=method, attempts=len(group), passed=len(rates),
                           failed=len(group) - len(rates), pass_fraction=len(rates)/len(group),
                           mean_bob_rate_pass=float(np.mean(rates)) if rates else None))
    return result
