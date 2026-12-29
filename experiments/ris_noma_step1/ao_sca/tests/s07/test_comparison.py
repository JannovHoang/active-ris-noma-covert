"""S07. Kiem tra ghep cap, mau so va cach tinh toc do khi mot so seed truot."""
import json
import unittest
from dataclasses import asdict

from compact12.testing.design import COUNTS, SEEDS
from physics_update.v2.scenario import P
from ao_sca.ao import Settings
from ao_sca.bounds import CONFIG
from ao_sca.compare_s07 import (_ao, _flag, _key, _pso, _trial, collect, design,
                                reconcile, summarize, validate_reports)
from ao_sca.pso_baseline import SWEEPS
from ao_sca.timing_s07 import METHODS, schedule, timing_summary


def sample():
    # Tao du 19 diem de thu ca truong hop thieu hoac trung mot seed.
    common = dict(s01=CONFIG, options=dict(audit=True, controlled=True),
                  search_n=10000, test_n=100000, dep_margin=0.01, qos_margin=0.,
                  layouts=dict(accepted=[60000]), summary={"controlled": {}})
    files = {n: "sample" for n in ("bounds.py", "evaluator.py", "run_s02.py")}
    a = dict(**common, stage="S05", cases=[], settings=asdict(Settings()), source_sha256_lf=files)
    b = dict(**common, stage="S06", report_schema="S06.2", seeds=SEEDS,
             sweeps=SWEEPS, pso=P["pso"],
             source_sha256_lf={"experiments/ris_noma_step1/ao_sca/"+n: v for n, v in files.items()})
    rows = []
    for (part, lid, k, index), case in design([60000], ["controlled"]).items():
        rates, qos = [.21] * k, [.2] * k
        target = case["xi"] + .01
        order = list(reversed(range(k)))
        y = [.2] + [.8/k]*k + [.04]
        audit = dict(**case, layout_id=lid, k=k, role="test", samples=100000,
                     profile=CONFIG["physics_profile"], bounds_schema=CONFIG["schema"],
                     allocation=y, order=order, entropy=_key(lid, k, "test"), passed=True,
                     failed=[], bob_rate=4., public_rates_sic=rates, dep_empirical=.98, bob_outage=0.)
        search = dict(allocation=y, qos_target=qos, dep_target=target,
                      public_rates_sic=rates, dep_min=.98, violation_parts={"dep": 0.})
        ao = dict(part=part, layout_id=lid, k=k, case=case, order=order, allocation=y,
                  search_key=_key(lid, k, "search"), bounds=[[.001, .4], [.01, .5]],
                  found=True, audit=audit, search=search, rate_calls=10, derivative_calls=4,
                  evaluations=11, init_evaluations=1, sca_evaluations=7, brent_evaluations=3)
        a["cases"].append(ao)
        for method, sweeps in SWEEPS.items():
            for seed in SEEDS:
                rows.append(dict(part=part, layout_id=lid, k=k, **case, method=method, seed=seed,
                                 sweeps=sweeps, budget=30*sweeps, mb_lower=.001, mb_upper=.4,
                                 s_lower=.01, s_upper=.5, sic_order_1based=json.dumps([i+1 for i in order]),
                                 search_key=json.dumps(ao["search_key"]), test_key=json.dumps(audit["entropy"]),
                                 initial_key=json.dumps(_key(lid, k, "initial", seed, index)),
                                 update_key=json.dumps(_key(lid, k, "pso", seed, index)),
                                 search_feasible="True", violation=0., dep_target=target,
                                 qos_target_sic=json.dumps(qos), search_rates_sic=json.dumps(rates),
                                 passed="True", failed="", rb_test=4., test_rates_sic=json.dumps(rates),
                                 min_public_rate=.21, dep_empirical=.98, dep_gamma=.98, pfa=.5, pmd=.48,
                                 bob_outage=0.))
    return a, b, rows


class TestInput(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.rows = sample()
        self.parts = ["controlled"]
        self.ao = self.a["cases"][0]

    def test_counts_and_arbitrary_order(self):
        groups = collect(self.a, self.b, reversed(self.rows), self.parts)
        self.assertEqual(len(groups), 19)
        self.assertEqual(len(groups[0][1]), 7)
        self.assertEqual(len(design(list(range(60000, 60040)), ["sampled"])), len(COUNTS)*40*8)

    def test_duplicate_or_missing_seeds(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]]):
            with self.assertRaises(ValueError):
                collect(self.a, self.b, rows, self.parts)

    def test_wrong_order_bounds_or_channel(self):
        row = self.rows[0]
        for key, value in (("sic_order_1based", "[1,2]"), ("mb_upper", .5),
                           ("test_key", row["search_key"]), ("search_key", "[]"),
                           ("power_dbm", 26), ("xi", .77), ("budget", 1800), ("update_key", "[]")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _pso(dict(row, **{key: value}), self.ao)

    def test_old_schema_or_wrong_settings(self):
        for changes in (dict(report_schema="S06"), dict(test_n=10000), dict(dep_margin=0.)):
            with self.assertRaises(ValueError):
                validate_reports(self.a, dict(self.b, **changes), self.parts)

    def test_incomplete_audit(self):
        for v in ("", "yes", None):
            with self.assertRaises(ValueError):
                _flag(v)
        self.ao["audit"]["allocation"] = [0., 1.]
        with self.assertRaises(ValueError):
            _ao(self.ao, self.ao["case"])

    def test_search_infeasible_still_counts(self):
        changed = dict(self.rows[0], search_feasible="False", violation=.01,
                       dep_gamma=.855, search_rates_sic="")
        run = _pso(changed, self.ao)
        self.assertFalse(run["feasible"])
        self.assertTrue(run["passed"])
        self.assertIsNone(run["qos_search_slack"])

    def test_threshold_equality_and_invalid_rates(self):
        def trial(rate):
            return _trial("AO", None, 2, .85, True, [.2, .2], .86, True, [], 4.,
                          [rate, .2], .85, .1, 10)
        self.assertEqual(trial(.2)["qos_test_slack"], 0.)
        for bad in (.199999, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                trial(bad)

    def test_counters_reconciled(self):
        groups = collect(self.a, self.b, self.rows, self.parts)
        table, _, _ = summarize(groups)
        self.a["summary"]["controlled"] = dict(cases=19, found=19, passed=18, failed_checks={})
        with self.assertRaises(ValueError):
            reconcile(table[:1], self.a, self.b)


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.groups = collect(*sample(), ["controlled"])[:2]

    @staticmethod
    def fail(run):
        run.update(passed=False, failed="public_qos", qos_test_slack=-.001, rb_test=99.)

    def test_equal_weight_per_case_and_no_best_seed(self):
        # Trung binh hai seed dat (2 va 6) la 4. Tinh huong sau co ca ba seed dat 10.
        runs = self.groups[0][1]
        self.fail(runs[1])
        runs[2]["rb_test"], runs[3]["rb_test"] = 2., 6.
        for run in self.groups[1][1][1:4]:
            run["rb_test"] = 10.
        stats = summarize(self.groups)[0][1]
        self.assertEqual((stats["passed"], stats["attempts"]), (5, 6))
        self.assertEqual(stats["common_cases"], 2)
        self.assertEqual(stats["strict_cases"], 1)
        self.assertEqual(stats["mean_rb_common"], 7.)
        self.assertEqual(stats["mean_rb_strict"], 10.)

    def test_empty_intersection_does_not_mean_zero_rate(self):
        self.fail(self.groups[0][1][0])
        for run in self.groups[1][1][4:]:
            self.fail(run)
        for row in summarize(self.groups)[0]:
            self.assertEqual(row["common_cases"], 0)
            self.assertIsNone(row["mean_rb_common"])
            self.assertIsNone(row["mean_rb_strict"])

    def test_timing_balanced_and_missing_replay(self):
        for name in METHODS:
            self.assertEqual(sorted(seq.index(name) for _, _, seq in schedule()), [0, 1, 2])
        rows = [dict(k=2, case_index=i, repeat=j, method=m, seconds=1.)
                for i in range(19) for j, _, seq in schedule() for m in seq]
        self.assertEqual(timing_summary(rows)["AO"]["runs"], 57)
        with self.assertRaises(ValueError):
            timing_summary(rows[1:])
