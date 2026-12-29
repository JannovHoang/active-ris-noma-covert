"""S07.1. Kiem tra dinh danh, toc do theo tung tinh huong va su dung lai thoi gian."""
import csv
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from compact12.testing.design import COUNTS, SEEDS
from physics_update.v2.scenario import P
from ao_sca.ao import Settings
from ao_sca.bounds import CONFIG
from ao_sca.compare_s07 import (_ao, _flag, _key, _pso, _trial, collect, design,
                                reconcile, summarize, validate_reports)
from ao_sca.pso_baseline import SWEEPS
from ao_sca import run_s07
from ao_sca.timing_s07 import METHODS, read_timing, schedule, timing_summary
from physics_update.runtime import digest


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
        table, _, _, _ = summarize(groups)
        self.a["summary"]["controlled"] = dict(cases=19, found=19, passed=18, failed_checks={})
        with self.assertRaises(ValueError):
            reconcile(table[:1], self.a, self.b)


class TestComparison(unittest.TestCase):
    def setUp(self):
        self.groups = collect(*sample(), ["controlled"])[:2]

    @staticmethod
    def fail(run):
        run.update(passed=False, failed="public_qos", qos_test_slack=-.001, rb_test=99.)

    def test_same_k_different_cases_are_never_pooled(self):
        # Hai diem cung K nhung khac cong suat. Seed truot khong duoc tinh vao R_b.
        runs = self.groups[0][1]
        self.fail(runs[1])
        runs[2]["rb_test"], runs[3]["rb_test"] = 2., 6.
        for run in self.groups[1][1][1:4]:
            run["rb_test"] = 10.
        table, paired, trials, rates = summarize(self.groups)
        self.assertEqual([p["PSO5_rb"] for p in rates], [4., 10.])
        self.assertEqual(rates[0]["PSO5_passed_seeds"], "202|303")
        self.assertAlmostEqual(rates[0]["PSO5_std_rb"], 8. ** .5)
        self.assertEqual(rates[1]["PSO5_std_rb"], 0.)
        self.assertEqual((table[1]["passed"], table[1]["attempts"]), (5, 6))
        for r in table + paired + trials:
            self.assertFalse(any("rb" in key.lower() for key in r))

    def test_seed_from_another_case_rejected(self):
        self.groups[0][1][1] = self.groups[1][1][1]
        with self.assertRaisesRegex(ValueError, "Mixed case"):
            summarize(self.groups)

    def test_no_pass_is_missing_but_real_zero_is_kept(self):
        self.fail(self.groups[0][1][0])
        for r in self.groups[0][1][4:]:
            self.fail(r)
        self.groups[1][1][0]["rb_test"] = 0.
        first, other = summarize(self.groups)[3]
        self.assertIsNone(first["AO_rb"])
        self.assertIsNone(first["PSO60_rb"])
        self.assertIsNone(first["PSO60_std_rb"])
        self.assertEqual(first["PSO60_passed"], 0)
        self.assertEqual(other["AO_rb"], 0.)
        self.assertIsNone(other["AO_std_rb"])

    def test_one_passing_seed_has_no_sample_sd(self):
        for r in self.groups[0][1][1:3]:
            self.fail(r)
        r = summarize(self.groups)[3][0]
        self.assertEqual(r["PSO5_passed"], 1)
        self.assertEqual(r["PSO5_rb"], 4.)
        self.assertIsNone(r["PSO5_std_rb"])
        self.assertEqual(r["PSO5_passed_seeds"], "303")

    def test_sampled_cases_have_no_rb_output(self):
        for info, runs in self.groups:
            info["part"] = "sampled"
            for r in runs:
                r["part"] = "sampled"
                r["rb_test"] = 987.123
        table, paired, trials, rates = summarize(self.groups)
        self.assertEqual(rates, [])
        self.assertNotIn("987.123", json.dumps([table, paired, trials]))
        out = StringIO()
        with redirect_stdout(out):
            run_s07._show(table, rates)
        self.assertNotIn("Rb", out.getvalue())

    def test_changing_rates_cannot_change_aggregate_statistics(self):
        before = summarize(self.groups)
        for r in self.groups[1][1]:
            r["rb_test"] *= 2
        after = summarize(self.groups)
        self.assertEqual(before[:3], after[:3])
        self.assertEqual(before[3][0], after[3][0])
        self.assertNotEqual(before[3][1], after[3][1])


class TestTiming(unittest.TestCase):
    def setUp(self):
        # Tao bang thoi gian nho trong thu muc tam. Khong goi bo giai.
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve() / "S07_example"
        self.folder.mkdir()
        self.file = self.folder / "timing.csv"
        self.points = summarize(collect(*sample(), ["controlled"]))[3]
        self.rows = []
        for c in self.points:
            point = {k: c[k] for k in ("part", "layout_id", "k", "case_index", "power_dbm", "xi")}
            for repeat, seed, methods in schedule():
                for pos, name in enumerate(methods, 1):
                    self.rows.append(dict(**point, method=name, repeat=repeat, position=pos,
                                          seed=None if name == "AO" else seed, seconds=.01 * pos))
        self.sources = {"S05_example": "a", "S06_example": "b", "trials.csv": "c"}
        self.previous = dict(stage="S07", controlled_timing=timing_summary(self.rows),
                             inputs_sha256=self.sources,
                             options=dict(s05="S05_example", s06="S06_example",
                                          controlled=True, sampled=True, timing=True))
        self.save()

    def save(self):
        with self.file.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.previous["reports_sha256"] = {"timing.csv": digest(self.file)}
        (self.folder / "summary.json").write_text(json.dumps(self.previous), encoding="utf-8")

    def reuse(self):
        return read_timing(self.folder, self.previous, self.sources, self.points)

    def test_timing_balanced_and_reused(self):
        for name in METHODS:
            self.assertEqual(sorted(seq.index(name) for _, _, seq in schedule()), [0, 1, 2])
        rows = self.reuse()
        self.assertEqual(len(rows), 171)
        self.assertEqual(timing_summary(rows), self.previous["controlled_timing"])

    def test_reuse_inherits_folders_and_scope(self):
        with patch.object(run_s07, "BASE", self.folder.parent.resolve()):
            args, prev = run_s07._arguments(["--check", "--reuse-timing", self.folder.name])
        self.assertEqual((args.s05, args.s06), ("S05_example", "S06_example"))
        self.assertTrue(args.controlled and args.sampled)
        self.assertFalse(args.timing)
        self.assertEqual(prev["controlled_timing"], self.previous["controlled_timing"])

    def test_reuse_only_copies_timing_and_keeps_rates_per_case(self):
        # Xac nhan che do reuse khong goi lai benchmark hay nap mo phong.
        for name in ("S05_example", "S06_example"):
            path = self.folder.parent / name
            path.mkdir()
            (path / "summary.json").write_text("{}", encoding="utf-8")
        groups = collect(*sample(), ["controlled"])
        groups[0][1][0].update(passed=False, failed="public_qos", qos_test_slack=-.01)
        with (patch.object(run_s07, "BASE", self.folder.parent),
              patch.object(run_s07, "load", return_value=(groups, {}, {}, self.sources)),
              patch.object(run_s07, "reconcile"),
              patch.object(run_s07, "open_runtime", side_effect=AssertionError),
              patch.object(run_s07, "benchmark", side_effect=AssertionError),
              redirect_stdout(StringIO())):
            args, prev = run_s07._arguments(["--check", "--reuse-timing", self.folder.name, "--controlled"])
            dest = run_s07.run(args, 1, prev)
        data = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(data["timing_mode"], "reused")
        self.assertEqual(data["controlled_timing"], self.previous["controlled_timing"])
        self.assertEqual((dest / "timing.csv").read_bytes(), self.file.read_bytes())
        self.assertEqual(len(data["controlled_rates"]), 19)
        self.assertIsNone(data["controlled_rates"][0]["AO_rb"])
        with (dest / "controlled_rates.csv").open(encoding="utf-8-sig", newline="") as fp:
            self.assertEqual(next(csv.DictReader(fp))["AO_rb"], "-")
        for row in data["comparison"]:
            self.assertFalse(any("rb" in key.lower() for key in row))

    def test_missing_or_changed_timing_fails_closed(self):
        self.file.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed timing"):
            self.reuse()
        self.file.unlink()
        with self.assertRaises(ValueError):
            self.reuse()

    def test_different_input_rejected(self):
        with self.assertRaisesRegex(ValueError, "matching timing"):
            read_timing(self.folder, self.previous, {"trials.csv": "other"}, self.points)

    def test_incomplete_duplicate_or_wrong_seed(self):
        last = self.rows.pop()
        self.save()
        with self.assertRaises(ValueError):
            self.reuse()
        self.rows.append(self.rows[0])
        self.save()
        with self.assertRaises(ValueError):
            self.reuse()
        self.rows[-1] = dict(last, seed=999)
        self.save()
        with self.assertRaises(ValueError):
            self.reuse()

    def test_inconsistent_summary_rejected(self):
        self.previous["controlled_timing"]["AO"]["mean_seconds"] += 1
        with self.assertRaises(ValueError):
            self.reuse()
