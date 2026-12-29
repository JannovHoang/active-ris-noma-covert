"""S06. Tong hop theo luot chay, tinh huong va nhom K."""
from collections import Counter
import csv
import json
from statistics import mean, stdev

from compact12.testing.design import COUNTS, SEEDS
from physics_update.runtime import digest
from .pso_baseline import SWARM, SWEEPS, load_group


def _vector(values):
    return json.dumps(values, separators=(",", ":"), allow_nan=False)


def _check_pair(row, run, score):
    # Doi chieu ma tinh huong, thu tu SIC va dung nghiem truoc khi ghep hai pha.
    identity = dict(layout_id=row["layout_id"], k=row["k"], order=row["order"], **row["case"])
    if (any(run[k] != v for k, v in identity.items()) or run["search_entropy"] != row["search_key"]
            or run["budget"] != SWARM * SWEEPS[run["method"]]):
        raise ValueError("Mixed search cases")
    if score is not None:
        identity.update(method=run["method"], seed=run["seed"], allocation=run["allocation"])
        if (any(score[k] != v for k, v in identity.items()) or score["role"] != "test"
                or score["entropy"] == row["search_key"] or score["samples"] != 100000):
            raise ValueError("Mixed search and audit trials")


def _trial(info, row, run, score):
    # Giup doi chieu voi S05 theo (part, layout_id, k, case_index) va theo seed.
    y = run["allocation"]
    a = score or {}
    mb_bounds, s_bounds = row["bounds"]
    rates = a.get("public_rates_sic")
    # search_qos chua nguong yeu cau. Lich su chi luu toc do khi gbest kha thi.
    search_rates = run["history"][-1]["gbest_public_rates_sic"]
    if (search_rates is not None) != run["search_feasible"]:
        raise ValueError("Unexpected GBest rate history")
    return dict(**info, sweeps=run["sweeps"], budget=run["budget"],
                mb_lower=mb_bounds[0], mb_upper=mb_bounds[1], s_lower=s_bounds[0], s_upper=s_bounds[1],
                mb=y[0], public_by_id=_vector(y[1:-1]), s=y[-1],
                sic_order_1based=_vector([i+1 for i in row["order"]]),
                search_key=_vector(row["search_key"]), test_key=_vector(a["entropy"]) if a else None,
                initial_key=_vector(run["initial_entropy"]), update_key=_vector(run["update_entropy"]),
                search_feasible=run["search_feasible"], violation=run["violation"],
                rb_search=run["search_bob_rate"], dep_gamma=run["search_dep"],
                dep_target=run["search_target"], qos_target_sic=_vector(run["search_qos"]),
                search_rates_sic=_vector(search_rates) if search_rates is not None else None,
                passed=a.get("passed"), failed="|".join(a.get("failed", [])),
                rb_test=a.get("bob_rate"), dep_empirical=a.get("dep_empirical"),
                lambda_w=a.get("lambda_empirical_w"), pfa=a.get("pfa"), pmd=a.get("pmd"),
                bob_outage=a.get("bob_outage"), min_public_rate=min(rates) if rates else None,
                test_rates_sic=_vector(rates) if rates else None, seconds_pso=run["seconds_pso"],
                seconds_total=run["seconds_total"], seconds_audit=a.get("seconds_audit"))


def _case(info, runs):
    # Khong chon seed tot nhat. Chi lay trung binh R_b cua cac luot dat.
    if [r["seed"] for r in runs] != SEEDS:
        raise ValueError("Missing, duplicate or reordered PSO seeds")
    audited = runs[0]["passed"] is not None
    if any((r["passed"] is not None) != audited for r in runs):
        raise ValueError("Partial audit")
    passed = [r for r in runs if r["passed"]]
    rates = [r["rb_test"] for r in passed]
    return dict(**info, attempts=len(runs), search_feasible=sum(r["search_feasible"] for r in runs),
                passed=len(passed) if audited else None,
                passed_seeds="|".join(str(r["seed"]) for r in passed),
                mean_rb_pass=mean(rates) if rates else None,
                std_rb_pass=stdev(rates) if len(rates) >= 2 else None,
                mean_seconds=mean(r["seconds_total"] for r in runs))


def _stats(cases, trials):
    n = len(trials)
    if not cases or n != len(cases) * len(SEEDS):
        raise ValueError("Incomplete PSO trial set")
    result = dict(cases=len(cases), attempts=n, evaluations=sum(t["budget"] for t in trials),
                  search_feasible=sum(t["search_feasible"] for t in trials),
                  mean_seconds=mean(t["seconds_total"] for t in trials))
    if trials[0]["passed"] is not None:
        # Moi luot chi dem mot lan trong ty le dat, co the hong nhieu rang buoc.
        failed = Counter(flag for t in trials for flag in t["failed"].split("|") if flag)
        rates = [t["rb_test"] for t in trials if t["passed"]]
        result.update(passed=len(rates), pass_percent=100.*len(rates)/n,
                      mean_rb_passing_trials=mean(rates) if rates else None,
                      cases_with_pass=sum(c["passed"] > 0 for c in cases),
                      cases_all_pass=sum(c["passed"] == len(SEEDS) for c in cases),
                      failed_checks=dict(failed))
    return result


def _summarize(cases, trials, parts):
    summary = {}
    for part, expected in parts.items():
        summary[part] = {}
        for method, sweeps in SWEEPS.items():
            points = [r for r in cases if r["part"] == part and r["method"] == method]
            runs = [r for r in trials if r["part"] == part and r["method"] == method]
            ids = {(r["layout_id"], r["k"], r["case_index"]) for r in points}
            if len(ids) != expected or len(points) != expected:
                raise ValueError(f"Incomplete or duplicate {part} cases")
            stats = _stats(points, runs)
            stats["by_k"] = {str(k): _stats([c for c in points if c["k"] == k],
                                            [t for t in runs if t["k"] == k]) for k in COUNTS}
            summary[part][method] = stats
            print(f"{part} | PSO {sweeps}: search feasible {stats['search_feasible']}/{len(runs)}")
            if "passed" in stats:
                print(f"  audit: {stats['passed']}/{len(runs)} ({stats['pass_percent']:.4f}%)"
                      f", all seeds passed: {stats['cases_all_pass']}/{expected}")
                print(f"  failed checks: {stats['failed_checks']}")
    return summary


def _write(path, rows):
    # Ghi tuan tu de khong nap tat ca lich su 60 vong vao RAM.
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    temp.replace(path)


def _rounds(tasks, audit, cases, trials):
    for job, path, key, audit_path in tasks:
        rows, search_id = load_group(path, key)
        scores = load_group(audit_path, search_id)[0] if audit else [None] * len(rows)
        for row, checked, point in zip(rows, scores, job[2], strict=True):
            if (row["layout_id"], row["k"], row["part"], row["case"]) != (
                    job[0]["layout_id"], job[1], *point):
                raise ValueError("Different group or operating point")
            info = dict(part=row["part"], layout_id=row["layout_id"], k=row["k"], **row["case"])
            runs = row["runs"]
            if len(runs) != len(SEEDS)*len(SWEEPS):
                raise ValueError("Missing PSO trials")
            grouped = {method: [] for method in SWEEPS}
            for run, score in zip(runs, checked if audit else [None]*len(runs), strict=True):
                if audit and score is None:
                    raise ValueError("Missing independent evaluation")
                _check_pair(row, run, score)
                label = dict(**info, method=run["method"], seed=run["seed"])
                item = _trial(label, row, run, score)
                trials.append(item)
                grouped[run["method"]].append(item)
                # Khi chua co nghiem kha thi, de trong cot toc do hoi tu.
                for step in run["history"]:
                    ok = step["gbest_feasible"]
                    yield dict(**label, sweep=step["sweep"], evaluations=step["evaluations"],
                               inertia=step["inertia_used_for_update"], feasible=ok,
                               best_search_rate=step["gbest_score"] if ok else None,
                               violation=step["gbest_violation"], mb=step["gbest_mb"],
                               s=step["gbest_s"], dep_gamma=step["gbest_dep_min"])
            for name, group in grouped.items():
                cases.append(_case(dict(**info, method=name), group))


def report(folder, tasks, audit, parts):
    cases, trials = [], []
    _write(folder / "rounds.csv", _rounds(tasks, audit, cases, trials))
    summary = _summarize(cases, trials, parts)
    _write(folder / "trials.csv", trials)
    _write(folder / "cases.csv", cases)
    files = {name: digest(folder / name) for name in ("rounds.csv", "trials.csv", "cases.csv")}
    return dict(summary=summary, reports_sha256=files)
