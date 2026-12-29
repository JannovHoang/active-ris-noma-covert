"""S08.1. Kiem tra bang lich su nho, khong can ket qua tren may nguoi dung."""
from math import isnan, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ao_sca.convergence import (CASES, SEEDS, _point, _selected, aggregate, ao_trace,
                                check_reference, collect, pso_trace)
from ao_sca.plot_s08 import _xy
from ao_sca.run_s05 import _write_csv
from ao_sca.run_s08 import endpoints

C2, C6 = CASES


def three(values, step=1):
    return [_point(C6, "PSO5", seed, step, 30 * step, rb)
            for seed, rb in zip(SEEDS, values, strict=True)]


class TestCurves(unittest.TestCase):
    def test_changing_support_can_lower_mean(self):
        # Seed 303 cai thien nhung seed 202 moi tham gia co toc do thap hon.
        a = aggregate(three([None, None, 3.68]))
        b = aggregate(three([None, 3.28, 3.80], 2))
        self.assertEqual(a["contributing_seeds"], "303")
        self.assertEqual(b["contributing_seeds"], "202|303")
        self.assertAlmostEqual(b["rb_search"], 3.54)
        self.assertLess(b["rb_search"], a["rb_search"])
        self.assertIsNone(a["sample_sd"])
        self.assertAlmostEqual(b["sample_sd"], .52 / sqrt(2))

    def test_missing_is_a_gap_but_zero_is_a_rate(self):
        rows = [aggregate(three([None]*3)), aggregate(three([0., None, None], 2))]
        self.assertIsNone(rows[0]["rb_search"])
        self.assertEqual(rows[0]["feasible_runs"], 0)
        x, y = _xy(rows, "evaluations")
        self.assertEqual(x, [30, 60])
        self.assertTrue(isnan(y[0]))
        self.assertEqual(y[1], 0.)

    def test_reject_mixing_even_at_same_k(self):
        for key, val in dict(part="sampled", layout_id=60001, k=2, case_index=9,
                             power_dbm=30., xi=.95, method="PSO60", round=2,
                             evaluations=60, inertia=.9).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = three([3., 4., 5.])
                rows[1][key] = val
                aggregate(rows)

    def test_missing_and_duplicate_seed_rejected(self):
        rows = three([None, 4., 5.])
        for group in (rows[1:], [rows[0], rows[1], rows[1]]):
            with self.assertRaises(ValueError):
                aggregate(group)

    def test_endpoint_is_local_to_case_and_seed(self):
        points = three([None, None, 4.]) + three([None, 4., 5.], 2)
        points.append(_point(C2, "PSO5", 101, 1, 30, 3.))
        table = endpoints(points)
        self.assertEqual(len(table), 4)
        self.assertEqual([r["first_feasible_round"] for r in table], [None, 2, 1, 1])
        self.assertIsNone(table[0]["final_rb_search"])
        self.assertEqual(table[1]["first_feasible_evaluations"], 60)


def ao_case():
    # Them chi phi phu de kiem tra khong cong nham vao so lan cham S01.
    history = [dict(iteration=i, rb_before=before, rb_sca=after, rb_after=after, dep=.86,
                    min_public_rate=.20, outage=.10, sca_evaluations=4, brent_evaluations=1)
               for i, before, after in [(1, 3., 4.), (2, 4., 4.)]]
    return dict(**C2, case=C2, trace=history, found=True, rounds=2, init_evaluations=2,
                sca_evaluations=8, brent_evaluations=2, evaluations=12, rate_calls=25,
                derivative_calls=6, rb_start=3., rb_initial=4., rb_search=4.)


class TestAO(unittest.TestCase):
    def test_start_and_actual_stop_without_padding(self):
        points = ao_trace(C2, ao_case())
        self.assertEqual(_xy(points, "round"), ([0, 1, 2], [3., 4., 4.]))
        self.assertEqual(_xy(points, "evaluations")[0], [2, 7, 12])
        self.assertEqual(endpoints(points)[0]["first_feasible_round"], 0)
        self.assertIsNone(aggregate(points[:1])["sample_sd"])

    def test_broken_chain_or_threshold(self):
        for key, value in dict(rb_before=4.1, rb_sca=2., dep=.85, min_public_rate=.19,
                               outage=.11, iteration=3, brent_evaluations=-1).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                row = ao_case()
                row["trace"][1][key] = value
                ao_trace(C2, row)

    def test_mismatched_ao_totals_or_case(self):
        for key, value in dict(rounds=3, rb_search=5., evaluations=13, found=False).items():
            with self.assertRaises(ValueError):
                ao_trace(C2, {**ao_case(), key: value})
        with self.assertRaises(ValueError):
            ao_trace(C6, ao_case())


def steps(n=5):
    # Vong 1 chua kha thi, tu vong 2 tro di moi co diem tren do thi.
    return [dict(sweep=str(t), evaluations=str(30*t), feasible=str(t > 1),
                 inertia="" if t == 1 else str(.9 - .5 * (t-2)/(n-2)),
                 best_search_rate="" if t == 1 else str(t), dep_gamma="0.86",
                 violation="1" if t == 1 else "0") for t in range(1, n+1)]


def pso(rows, **kwargs):
    trial = dict(search_feasible="True", rb_search="5", passed="False", rb_test="7")
    return pso_trace(C6, "short", 101, rows, {**trial, **kwargs})


class TestPSO(unittest.TestCase):
    def test_audit_does_not_select_or_score_rounds(self):
        a = pso(steps())
        b = pso(steps()[::-1], passed="True", rb_test="500")
        self.assertEqual(a, b)
        self.assertEqual(a[-1]["rb_search"], 5.)
        self.assertEqual(a[-1]["evaluations"], 150)
        self.assertIsNone(a[0]["rb_search"])

    def test_short_has_own_inertia_and_budget(self):
        full = pso_trace(C6, "full", 101, steps(60), dict(search_feasible="True", rb_search="60"))
        self.assertEqual(full[-1]["evaluations"], 1800)
        self.assertNotEqual(pso(steps())[2]["inertia"], full[2]["inertia"])
        with self.assertRaises(ValueError):
            pso(steps(60)[:5])

    def test_invalid_round_or_decreasing_gbest(self):
        for key, value in dict(sweep="1", evaluations="61", best_search_rate="1",
                               violation="1", dep_gamma="0.85", inertia="nan").items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = steps()
                data[2][key] = value
                pso(data)
        with self.assertRaises(ValueError):
            pso(steps()[1:])

    def test_never_feasible_has_no_rate_even_if_audit_passed(self):
        data = steps()
        for r in data:
            r.update(feasible="False", best_search_rate="", violation="0.1")
        run = pso(data, search_feasible="False", passed="True")
        self.assertTrue(all(p["rb_search"] is None for p in run))

    def test_cannot_lose_feasible_gbest_or_change_terminal_score(self):
        data = steps()
        data[2].update(feasible="False", best_search_rate="", violation="0.1")
        with self.assertRaises(ValueError):
            pso(data)
        with self.assertRaises(ValueError):
            pso(steps(), rb_search="6")


def reference():
    return dict(revision="S07.1", stage="S07", report_schema="S07.case_rates.v1",
                options=dict(s05="S05_x", s06="S06_x", controlled=True),
                controlled_rates=[C2, C6], inputs_sha256={"trials.csv": "abc"})


class TestInput(unittest.TestCase):
    def test_reject_old_or_incomplete_reference(self):
        check_reference(reference())
        for key, value in dict(revision="S07", options={"controlled": False},
                               controlled_rates=[C2, C2]).items():
            with self.assertRaises(ValueError):
                check_reference({**reference(), key: value})

    def test_select_exact_cases_and_detect_wrong_power_or_xi(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rounds.csv"
            _write_csv(path, [C6, dict(C6, part="sampled"), dict(C2, case_index=12), C2])
            self.assertEqual([c for c, _ in _selected(path)], [C6, C2])
            for bad in (dict(C2, power_dbm=30), dict(C6, xi=.80)):
                _write_csv(path, [bad])
                with self.assertRaises(ValueError):
                    list(_selected(path))

    def test_modified_inputs_rejected_before_aggregation(self):
        # Kiem tra ma bam ma khong phu thuoc thu muc bao cao thuc.
        with patch("ao_sca.convergence.read_json", return_value=reference()), \
             patch("ao_sca.convergence.load") as load, \
             patch("ao_sca.convergence.digest", return_value="different"):
            folder = Path("example")
            load.return_value = ([], {}, {}, {})
            with self.assertRaisesRegex(ValueError, "reference"):
                collect(folder, lambda name, stage: folder)
            b = dict(reports_sha256={"rounds.csv": "expected"})
            load.return_value = ([], {}, b, reference()["inputs_sha256"])
            with self.assertRaisesRegex(ValueError, "rounds.csv"):
                collect(folder, lambda name, stage: folder)
