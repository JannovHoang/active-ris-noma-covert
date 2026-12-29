"""S08.1. Doc lich su tim kiem cua hai tinh huong kiem soat, khong chay lai bo giai."""
import csv
from math import isclose, isfinite
from statistics import mean, stdev

from compact12.testing.design import SEEDS
from physics_update.runtime import digest, read_json
from physics_update.v2.scenario import P
from .compare_s07 import NAMES, load, _flag, _require
from .pso_baseline import SWARM, SWEEPS

# Ma tinh huong khac nhau theo K ngay ca khi cong suat va xi giong nhau.
CASES = (dict(part="controlled", layout_id=60000, k=2, case_index=13, power_dbm=35., xi=.85),
         dict(part="controlled", layout_id=60000, k=6, case_index=10, power_dbm=35., xi=.85))
METHODS = ("AO", *NAMES.values())


def _same(row, case):
    return all(row[key] == value for key, value in case.items())


def _selected(path):
    # Doc lan luot tung dong de khong nap lich su 1600 tinh huong vao RAM.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["part"] != "controlled":
                continue
            tag = int(r["layout_id"]), int(r["k"]), int(r["case_index"])
            for c in CASES:
                if tag == (c["layout_id"], c["k"], c["case_index"]):
                    _require((float(r["power_dbm"]), float(r["xi"])) == (c["power_dbm"], c["xi"]),
                             f"Wrong power or xi in {path.name} for {tag}")
                    yield c, r
                    break


def _point(case, method, seed, step, cost, rb, inertia=None):
    # Gia tri 0 hop le khac voi viec chua co nghiem kha thi (None).
    _require(rb is None or (isfinite(rb) and rb >= 0), "Invalid search rate")
    return dict(**case, method=method, seed=seed, round=step, evaluations=cost,
                feasible=rb is not None, rb_search=rb, inertia=inertia)


def ao_trace(case, row):
    """Vong 0 la dau ra S02. Moi vong tiep theo ket thuc sau ca SCA va Brent."""
    _require(_same({**row, **row["case"]}, case) and row["found"] is True
             and len(row["trace"]) == row["rounds"] > 0, "Wrong or incomplete AO history")
    total = row["init_evaluations"]
    _require(type(total) is int and total > 0, "Missing S02 cost")
    result = [_point(case, "AO", None, 0, total, row["rb_start"])]
    sca = brent = 0
    for t, step in enumerate(row["trace"], 1):
        _require(step["iteration"] == t and step["rb_before"] == result[-1]["rb_search"]
                 and step["rb_before"] <= step["rb_sca"] <= step["rb_after"],
                 f"Broken AO history at round {t}")
        _require(case["xi"] + P["dep_search_margin"] <= step["dep"] <= 1
                 and step["min_public_rate"] >= P["qos_public"] + P["qos_search_margin"]
                 and 0 <= step["outage"] <= P["outage_bob_max"], f"Infeasible AO round {t}")

        # Chi dem cac lan danh gia day du S01, ke ca tu khoi tao va backtracking.
        a, b = step["sca_evaluations"], step["brent_evaluations"]
        _require(type(a) is int and type(b) is int and min(a, b) > 0, "Invalid AO cost")
        sca += a
        brent += b
        total += a + b
        result.append(_point(case, "AO", None, t, total, step["rb_after"]))

    _require((sca, brent, total) == (row["sca_evaluations"], row["brent_evaluations"],
                                    row["evaluations"])
             and result[1]["rb_search"] == row["rb_initial"]
             and result[-1]["rb_search"] == row["rb_search"], "S05 totals or rates differ")
    return result


def pso_trace(case, method, seed, steps, trial):
    """Kiem tra mot lan chay S06, giu dung lich quan tinh rieng cua lan chay do."""
    n = SWEEPS[method]
    _require(seed in SEEDS and len(steps) == n, f"Missing or extra steps for {method}/{seed}")
    result = []
    last = None
    for t, r in enumerate(sorted(steps, key=lambda x: int(x["sweep"])), 1):
        # Tong chi phi tren mot lan chay, khong cong chi phi cua ba seed.
        _require(int(r["sweep"]) == t and int(r["evaluations"]) == t * SWARM,
                 f"Invalid PSO sweep or cost for {method}/{seed} at {t}")
        w = None
        if t == 1:
            _require(r["inertia"] == "", "The initial swarm must not move")
        else:
            w = float(r["inertia"])
            lo, hi = P["pso"]["inertia_end"], P["pso"]["inertia_start"]
            expected = hi + (t - 2) / (n - 2) * (lo - hi)
            _require(isclose(w, expected, rel_tol=0, abs_tol=1e-12), "Wrong PSO schedule")

        # Gbest kha thi cua tung seed khong the mat di hay giam toc do.
        violation = float(r["violation"])
        ok = _flag(r["feasible"])
        _require(isfinite(violation) and violation >= 0 and ok == (violation == 0),
                 "Invalid PSO violation")
        if ok:
            rb = float(r["best_search_rate"])
            _require(last is None or rb >= last, "Decreasing feasible gbest")
            _require(case["xi"] + P["dep_search_margin"] <= float(r["dep_gamma"]) <= 1,
                     "Infeasible PSO search DEP")
            last = rb
        else:
            _require(last is None and r["best_search_rate"] == "", "Invalid infeasible gbest")
        result.append(_point(case, NAMES[method], seed, t, t * SWARM, last, w))

    # Khong dung rb_test hoac cot passed de chon seed cho duong hoi tu.
    _require(_flag(trial["search_feasible"]) == (last is not None)
             and (last is None or last == float(trial["rb_search"])),
             f"PSO endpoint differs from trials.csv for {method}/{seed}")
    return result


def aggregate(points):
    """Chi lay trung binh tai cung tinh huong, phuong phap va vong danh gia."""
    first = points[0]
    fields = (*CASES[0], "method", "round", "evaluations", "inertia")
    key = {name: first[name] for name in fields}
    expected = [None] if key["method"] == "AO" else SEEDS
    _require(key["method"] in METHODS and any(_same(key, c) for c in CASES)
             and all(_same(r, key) for r in points), "Mixed operating points or methods")
    _require(len(points) == len(expected) and {r["seed"] for r in points} == set(expected),
             "Duplicate or missing seed")
    # Chi seed co gbest kha thi tai vong nay moi dong gop vao trung binh.
    rates = {r["seed"]: r["rb_search"] for r in points if r["rb_search"] is not None}
    values = list(rates.values())
    return dict(**key, feasible_runs=len(values), runs=len(expected),
                contributing_seeds="|".join(str(s) for s in SEEDS if s in rates),
                rb_search=mean(values) if values else None,
                sample_sd=stdev(values) if len(values) >= 2 else None)


def _by_run(path, trials=False):
    # Dinh danh tai day da duoc kiem tra ca P va xi trong _selected.
    data = {}
    for case, row in _selected(path):
        tag = case["k"], case["case_index"], row["method"], int(row["seed"])
        _require(tag[2] in SWEEPS and tag[3] in SEEDS, f"Unknown PSO run {tag}")
        if trials:
            _require(tag not in data, f"Duplicate PSO trial {tag}")
            data[tag] = row
        else:
            data.setdefault(tag, []).append(row)
    return data


def check_reference(report):
    # S07.1 chi xac dinh cap bao cao nguon, khong cap gia tri toc do cho S08.1.
    _require(report.get("revision") == "S07.1" and report.get("stage") == "S07"
             and report.get("report_schema") == "S07.case_rates.v1"
             and report["options"]["controlled"] is True, "Expected S07.1 with controlled cases")
    for c in CASES:
        _require(sum(_same(r, c) for r in report["controlled_rates"]) == 1,
                 f"S07.1 case missing or duplicated: {c}")


def collect(s07, resolve):
    report = read_json(s07 / "summary.json")
    check_reference(report)
    s05 = resolve(report["options"]["s05"], "S05")
    s06 = resolve(report["options"]["s06"], "S06")

    # Dung lai kiem tra cua S07.1 ve kenh, thu tu SIC, can va bo seed.
    _, a, b, sources = load(s05, s06, ["controlled"])
    _require(sources == report["inputs_sha256"], "S05/S06 differ from the S07.1 reference")
    history = s06 / "rounds.csv"
    sha = digest(history)
    _require(sha == b["reports_sha256"]["rounds.csv"], "Changed S06 rounds.csv")
    sources.update({"rounds.csv": sha, s07.name: digest(s07 / "summary.json")})

    steps = _by_run(history)
    trials = _by_run(s06 / "trials.csv", trials=True)
    raw, curves, details = [], [], []
    for c in CASES:
        # Xu ly tron ven mot tinh huong truoc khi chuyen sang tinh huong ke tiep.
        row = next(r for r in a["cases"] if _same({**r, **r["case"]}, c))
        ao = ao_trace(c, row)
        raw.extend(ao)
        curves.extend(aggregate([p]) for p in ao)
        details.append(dict(**c, search_key=row["search_key"],
                            sic_order_1based=[i+1 for i in row["order"]], bounds=row["bounds"],
                            ao_stop=row["stop"], init_rate_calls=row["rate_calls"],
                            derivative_calls=row["derivative_calls"]))
        for method in SWEEPS:
            runs = []
            for seed in SEEDS:
                tag = c["k"], c["case_index"], method, seed
                _require(tag in steps and tag in trials, f"Missing S06 history for {tag}")
                run = pso_trace(c, method, seed, steps[tag], trials[tag])
                raw.extend(run)
                runs.append(run)
            # Mo rong theo chieu seed, khong tinh trung binh theo vong.
            curves.extend(aggregate(group) for group in zip(*runs, strict=True))
    return raw, curves, details, sources
