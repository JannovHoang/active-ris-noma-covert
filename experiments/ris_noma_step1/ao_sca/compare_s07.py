"""S07.1. Chi so sanh R_b giua cac phuong phap trong cung mot tinh huong."""
from collections import Counter
import csv
from dataclasses import asdict
import json
from math import isclose, isfinite
from statistics import mean, stdev

from compact12.testing.design import COUNTS, N_FIXED, NUMBER, SEEDS, grid
from physics_update.runtime import digest, read_json
from physics_update.v2.scenario import P, cases
from .ao import Settings
from .bounds import CONFIG
from .pso_baseline import SWARM, SWEEPS
from .timing_s07 import METHODS

NAMES = {"short": "PSO5", "full": "PSO60"}
SIZES = {"controlled": N_FIXED, "sampled": NUMBER * len(COUNTS) * P["cases_per_layout"]}
QOS = P["qos_public"]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _flag(value):
    if value not in ("True", "False"):
        raise ValueError("Missing or invalid boolean. Both stages must include --audit.")
    return value == "True"


def validate_reports(a, b, parts):
    # Dung dung ban bao cao tach nguong QoS va toc do thuc te.
    _require(b.get("report_schema") == "S06.2",
             "Expected S06.2. Use the corrected S06 scripts and --check --resume <S06_FOLDER>.")
    _require(a["stage"] == "S05" and b["stage"] == "S06", "Wrong stages")
    _require(a["settings"] == asdict(Settings()) and b["pso"] == P["pso"]
             and b["seeds"] == SEEDS and b["sweeps"] == SWEEPS, "Changed solver settings")
    for report in (a, b):
        _require(report["s01"] == CONFIG and report["options"]["audit"]
                 and report["search_n"] == P["samples"]["search"]
                 and report["test_n"] == P["samples"]["test"]
                 and report["dep_margin"] == P["dep_search_margin"]
                 and report["qos_margin"] == P["qos_search_margin"], "Different audit protocol")
        for part in parts:
            _require(report["options"][part] and part in report["summary"], f"Missing {part} data")
    for name in ("bounds.py", "evaluator.py", "run_s02.py"):
        key = "experiments/ris_noma_step1/ao_sca/" + name
        _require(a["source_sha256_lf"][name] == b["source_sha256_lf"][key],
                 f"S05 and S06 differ in {name}")
    if "sampled" in parts:
        _require(a["layouts"] == b["layouts"], "Different screened layouts")
    _require(a["layouts"]["accepted"][0] == b["layouts"]["accepted"][0],
             "Different controlled layout")


def design(layouts, parts):
    # Dung lai 19 diem kiem soat va 8 cap (P, xi) tren moi bo tri cua T13.
    expected = {}
    fixed = grid()
    if "sampled" in parts:
        _require(len(set(layouts)) == len(layouts) == NUMBER, "Expected 40 different layouts")
    for lid in layouts:
        sampled = cases(lid) if "sampled" in parts else []
        for k in COUNTS:
            for part in parts:
                points = sampled if part == "sampled" else (fixed[k] if lid == layouts[0] else [])
                for c in points:
                    expected[part, lid, k, c["case_index"]] = c
    _require(len(expected) == sum(SIZES[p] for p in parts), "Unexpected design size")
    return expected


def _key(lid, k, role, seed=0, index=0):
    return [P["root_seed"], lid, k, P["streams"][role], seed, index]


def _trial(method, seed, k, xi, feasible, search_rates, search_dep, passed, failed,
           rb, rates, dep, outage, evaluations, rate_calls=0, derivative_calls=0):
    # Khong loai luot chua kha thi khi tim kiem. Ket qua test duoc cham rieng.
    _require(type(passed) is bool and type(feasible) is bool and passed == (not failed),
             "Missing or inconsistent audit result")
    _require(len(rates) == k and min(rates) >= 0 and rb >= 0 and evaluations > 0
             and all(isfinite(x) for x in [rb, *rates, dep, outage, search_dep])
             and 0 <= dep <= 1 and 0 <= outage <= 1, "Invalid metrics")
    _require((min(rates) < QOS) == ("public_qos" in failed)
             and (dep < xi) == ("dep" in failed)
             and (outage > P["outage_bob_max"]) == ("bob_outage" in failed),
             "Inconsistent audit threshold or flags")
    # Cac luot PSO khong kha thi khong co toc do cong khai trong lich su S06.
    _require((search_rates is not None) == feasible, "Missing or unexpected search rates")
    if feasible:
        _require(len(search_rates) == k and all(isfinite(x) and x >= QOS for x in search_rates)
                 and search_dep >= xi + P["dep_search_margin"], "Inconsistent feasible search")
    return dict(method=method, seed=seed, feasible=feasible, passed=passed,
                failed="|".join(failed), rb_test=rb,
                qos_search_slack=min(search_rates) - QOS if feasible else None,
                qos_test_slack=min(rates) - QOS, min_public_rate=min(rates),
                dep_search_slack=search_dep - (xi + P["dep_search_margin"]),
                dep_test_slack=dep - xi, dep_empirical=dep, bob_outage=outage,
                evaluations=evaluations, init_rate_calls=rate_calls, derivative_calls=derivative_calls)


def _ao(row, case):
    lid, k = row["layout_id"], row["k"]
    _require(row["case"] == case and row["found"] and "audit" in row,
             "S05 requires a complete audited solution for each case")
    # Chi dung nghiem cuoi S05, khong dung initial_audit cua vong S04.
    a, s = row["audit"], row["search"]
    _require(a["role"] == "test" and a["samples"] == P["samples"]["test"]
             and a["profile"] == CONFIG["physics_profile"] and a["bounds_schema"] == CONFIG["schema"]
             and a["layout_id"] == lid and a["k"] == k and all(a[t] == v for t, v in case.items())
             and a["allocation"] == s["allocation"] == row["allocation"]
             and a["order"] == row["order"] and sorted(row["order"]) == list(range(k))
             and row["search_key"] == _key(lid, k, "search") and a["entropy"] == _key(lid, k, "test"),
             "Inconsistent S05 solution, audit bank or SIC order")
    _require(s["qos_target"] == [QOS] * k and s["dep_target"] == case["xi"] + P["dep_search_margin"]
             and all(v == 0 for v in s["violation_parts"].values())
             and row["evaluations"] == sum(row[n + "_evaluations"] for n in ("init", "sca", "brent")),
             "Inconsistent S05 search")
    return _trial("AO", None, k, case["xi"], True, s["public_rates_sic"], s["dep_min"],
                  a["passed"], a["failed"], a["bob_rate"], a["public_rates_sic"],
                  a["dep_empirical"], a["bob_outage"], row["evaluations"],
                  row["rate_calls"], row["derivative_calls"])


def _pso(row, ao):
    lid, k, case = ao["layout_id"], ao["k"], ao["case"]
    seed, method = int(row["seed"]), row["method"]
    _require(method in NAMES and seed in SEEDS and int(row["sweeps"]) == SWEEPS[method]
             and int(row["budget"]) == SWARM * SWEEPS[method], "Wrong seed or PSO budget")
    # S06 dung chi so tu 1 trong CSV, S05 dung chi so tu 0 trong JSON.
    bounds = [[float(row[v + "_lower"]), float(row[v + "_upper"])] for v in ("mb", "s")]
    _require(float(row["power_dbm"]) == case["power_dbm"] and float(row["xi"]) == case["xi"]
             and bounds == ao["bounds"]
             and json.loads(row["sic_order_1based"]) == [i+1 for i in ao["order"]]
             and json.loads(row["search_key"]) == ao["search_key"]
             and json.loads(row["test_key"]) == ao["audit"]["entropy"], "Unpaired search or audit")
    for field, role in (("initial_key", "initial"), ("update_key", "pso")):
        _require(json.loads(row[field]) == _key(lid, k, role, seed, case["case_index"]),
                 "Different initial swarm or PSO update stream")
    feasible = _flag(row["search_feasible"])
    _require(float(row["dep_target"]) == case["xi"] + P["dep_search_margin"]
             and json.loads(row["qos_target_sic"]) == [QOS] * k
             and (float(row["violation"]) == 0) == feasible, "Different search thresholds")
    rates = json.loads(row["test_rates_sic"])
    _require(min(rates) == float(row["min_public_rate"])
             and isclose(float(row["dep_empirical"]), float(row["pfa"]) + float(row["pmd"]),
                         rel_tol=0, abs_tol=1e-14), "Invalid S06 rate or DEP")
    return _trial(NAMES[method], seed, k, case["xi"], feasible,
                  json.loads(row["search_rates_sic"]) if row["search_rates_sic"] else None,
                  float(row["dep_gamma"]), _flag(row["passed"]),
                  row["failed"].split("|") if row["failed"] else [],
                  float(row["rb_test"]), rates, float(row["dep_empirical"]),
                  float(row["bob_outage"]), int(row["budget"]))


def collect(a, b, rows, parts):
    validate_reports(a, b, parts)
    expected = design(a["layouts"]["accepted"], parts)
    sources, groups = {}, {}
    for r in a["cases"]:
        if r["part"] not in parts:
            continue
        key = r["part"], r["layout_id"], r["k"], r["case"]["case_index"]
        _require(key in expected and key not in sources, f"Duplicate or unexpected S05 case {key}")
        sources[key] = r
        groups[key] = {("AO", None): _ao(r, expected[key])}
    _require(sources.keys() == expected.keys(), "Incomplete S05 case set")

    # Khong phu thuoc thu tu dong CSV. Moi cap phuong phap va seed chi xuat hien mot lan.
    for r in rows:
        if r["part"] not in parts:
            continue
        key = r["part"], int(r["layout_id"]), int(r["k"]), int(r["case_index"])
        _require(key in sources, f"Unexpected S06 case {key}")
        run = _pso(r, sources[key])
        tag = run["method"], run["seed"]
        _require(tag not in groups[key], f"Duplicate S06 trial {key} {tag}")
        groups[key][tag] = run
    tags = [("AO", None)] + [(m, seed) for m in NAMES.values() for seed in SEEDS]
    result = []
    for key, case in sorted(expected.items()):
        _require(groups[key].keys() == set(tags), f"Missing PSO trial {key}")
        info = dict(part=key[0], layout_id=key[1], k=key[2], **case)
        # Gan dinh danh day du de khong tron seed cua hai tinh huong cung K.
        runs = [dict(**info, **groups[key][tag]) for tag in tags]
        result.append((info, runs))
    return result


def load(s05, s06, parts):
    a, b = (read_json(folder / "summary.json") for folder in (s05, s06))
    # Kiem tra truoc khi mo CSV. Khong can tai lai cac checkpoint hay rounds.csv.
    validate_reports(a, b, parts)
    path = s06 / "trials.csv"
    sha = digest(path)
    _require(sha == b["reports_sha256"]["trials.csv"], "Changed S06 trials.csv")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        groups = collect(a, b, csv.DictReader(stream), parts)
    sources = {p.name: digest(p / "summary.json") for p in (s05, s06)}
    sources["trials.csv"] = sha
    return groups, a, b, sources


def case_summary(info, runs):
    """Giu so luot cua moi tinh huong. Chi nhom controlled co bang toc do."""
    _require(info["part"] in SIZES and all(
        all(r[key] == value for key, value in info.items()) for r in runs
    ), "Mixed case identities in one report row")
    expected = {("AO", None)} | {(name, seed) for name in NAMES.values() for seed in SEEDS}
    _require(len(runs) == len(expected) and {(r["method"], r["seed"]) for r in runs} == expected,
             "Missing or duplicate solver/seed in one case")
    counts = dict(info)
    rates = dict(info) if info["part"] == "controlled" else None
    for name in METHODS:
        group = [r for r in runs if r["method"] == name]
        passed = [r for r in group if r["passed"]]
        counts[name + "_passed"] = len(passed)
        counts[name + "_attempts"] = len(group)
        if rates is None:
            continue

        # Mot AO duy nhat. PSO dung tat ca seed dat kiem dinh, khong chon seed tot nhat.
        values = [r["rb_test"] for r in passed]
        rates[name + "_passed"] = len(values)
        rates[name + "_attempts"] = len(group)
        rates[name + "_rb"] = mean(values) if values else None
        # Do lech chuan mau co mau so n-1, can it nhat hai seed dat.
        rates[name + "_std_rb"] = stdev(values) if len(values) >= 2 else None
        if name != "AO":
            rates[name + "_passed_seeds"] = "|".join(str(r["seed"]) for r in passed)
    return counts, rates


def summarize(groups):
    # Loai R_b truoc khi thong ke theo K hoac tren nhieu bo tri.
    paired, controlled, trials = [], [], []
    for info, runs in groups:
        counts, rates = case_summary(info, runs)
        paired.append(counts)
        if rates is not None:
            controlled.append(rates)
        trials.extend({k: v for k, v in r.items() if k != "rb_test"} for r in runs)

    table = []
    for part in sorted({p["part"] for p in paired}):
        # Khong gop 19 diem kiem soat voi 1600 tinh huong tren 40 bo tri.
        selections = [("all", COUNTS)] + [(str(k), [k]) for k in COUNTS]
        if part == "sampled":
            selections.append(("2-5", [2, 3, 4, 5]))
        for label, ks in selections:
            points = [p for p in paired if p["part"] == part and p["k"] in ks]
            if not points:
                continue
            for name in METHODS:
                rows = [r for r in trials if r["part"] == part and r["k"] in ks and r["method"] == name]
                # Mau so gom ca cac luot chua tim duoc nghiem kha thi khi tim kiem.
                passed = sum(r["passed"] for r in rows)
                failures = Counter(f for r in rows for f in r["failed"].split("|") if f)
                deficits = [-r["qos_test_slack"] for r in rows if r["qos_test_slack"] < 0]
                table.append(dict(
                    part=part, k=label, method=name, cases=len(points), attempts=len(rows),
                    search_feasible=sum(r["feasible"] for r in rows), passed=passed,
                    pass_percent=100 * passed / len(rows),
                    infeasible_but_passed=sum(not r["feasible"] and r["passed"] for r in rows),
                    feasible_but_failed=sum(r["feasible"] and not r["passed"] for r in rows),
                    cases_with_pass=sum(p[name + "_passed"] > 0 for p in points),
                    cases_all_pass=sum(p[name + "_passed"] == p[name + "_attempts"] for p in points),
                    failed_qos=failures["public_qos"], failed_dep=failures["dep"],
                    failed_outage=failures["bob_outage"], failed_sic=failures["sic"],
                    max_qos_deficit=max(deficits, default=None)))
    return table, paired, trials, controlled


def reconcile(table, a, b):
    # Doi chieu lai mau so va so luot dat voi ca hai bao cao dau vao.
    for row in table:
        if row["k"] == "2-5":
            continue
        part, name = row["part"], row["method"]
        source = (a["summary"][part] if name == "AO" else
                  b["summary"][part][{"PSO5": "short", "PSO60": "full"}[name]])
        if row["k"] != "all":
            source = source["by_k"][row["k"]]
        _require(source["cases"] == row["cases"] and source["passed"] == row["passed"]
                 and source.get("attempts", source["cases"]) == row["attempts"]
                 and source.get("search_feasible", source.get("found")) == row["search_feasible"]
                 and source["failed_checks"].get("public_qos", 0) == row["failed_qos"]
                 and source["failed_checks"].get("dep", 0) == row["failed_dep"],
                 f"Inconsistent totals in {part}, K={row['k']}, {name}")
