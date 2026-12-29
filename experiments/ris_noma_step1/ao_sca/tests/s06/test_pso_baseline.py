"""Kiem thu PSO va bao cao S06 tren bo tri phat trien."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ao_sca.bounds import allocation_domain
from ao_sca.evaluator import Evaluator
from ao_sca.pso_baseline import SEEDS, SWARM, SWEEPS, _save, load_group, run_group, run_pso
from ao_sca.report_s06 import _case, _check_pair, _stats, _trial
from physics_update.v2.evaluator import Evaluator as Legacy
from physics_update.v2.scenario import open_runtime, screen, search_context
from physics_update.v2.search import solve

ROOT = Path(__file__).resolve().parents[5]


class TestPSO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Dung bo tri phat trien, khong chon tham so tu 40 bo tri kiem thu.
        rt = open_runtime(ROOT)
        record = screen(rt, 40000, range(2, 7))
        cls.ev = Evaluator(rt, *search_context(rt, record, 6),
                           dict(case_index=0, power_dbm=35., xi=.85))
        cls.results = {}
        cls.calls = {}
        for name in SWEEPS:
            with patch.object(cls.ev, "evaluate", wraps=cls.ev.evaluate) as evaluate, \
                    patch.object(cls.ev, "assess", side_effect=AssertionError("test access")):
                cls.results[name] = run_pso(cls.ev, 101, name)
                cls.calls[name] = evaluate.call_count

    def test_expected_budgets_and_seeds(self):
        self.assertEqual(SEEDS, [101, 202, 303])
        self.assertEqual(SWARM, 30)
        self.assertEqual(SWEEPS, {"short": 5, "full": 60})
        self.assertEqual(self.calls, {"short": 150, "full": 1800})
        for method, run in self.results.items():
            self.assertEqual(run["budget"], self.calls[method])
            self.assertEqual(len(run["history"]), SWEEPS[method])
            self.assertEqual(run["search_samples"], 10000)
            self.assertEqual(run["search_target"], .86)

    def test_same_population_different_inertia(self):
        a, b = self.results["short"], self.results["full"]
        for key in ("initial_entropy", "update_entropy", "search_entropy", "order"):
            self.assertEqual(a[key], b[key])
        self.assertNotEqual(a["initial_entropy"], a["update_entropy"])
        self.assertEqual(a["history"][:2], b["history"][:2])
        # Tu vong 3, w giam voi buoc khac nhau vi tong so vong khac nhau.
        self.assertNotEqual(a["history"][2]["inertia_used_for_update"],
                            b["history"][2]["inertia_used_for_update"])
        for run in (a, b):
            inertia = [r["inertia_used_for_update"] for r in run["history"]]
            self.assertIsNone(inertia[0])
            np.testing.assert_allclose(inertia[1:], np.linspace(.9, .4, run["sweeps"]-1))

    def test_original_solver_and_repeatability(self):
        # Doi chieu truc tiep voi bo giai PSO goc tren evaluator Chuong 3.
        original = solve(self.ev, 101, 150, initial=None)
        for key, value in original.items():
            if key != "seconds_pso":
                self.assertEqual(value, self.results["short"][key])
        other = run_pso(self.ev, 202, "short")
        self.assertNotEqual(original["initial_entropy"], other["initial_entropy"])
        self.assertEqual(original["search_entropy"], other["search_entropy"])

    def test_closed_bounds_and_recomputed_search_score(self):
        ev = self.ev
        bounds = allocation_domain(ev.c, ev.layout)
        np.testing.assert_array_equal(ev.domain.array(), bounds.array())
        for name, run in self.results.items():
            with self.subTest(method=name):
                y = run["allocation"]
                self.assertTrue(bounds.mb.lower <= y[0] <= bounds.mb.upper)
                self.assertTrue(bounds.s.lower <= y[-1] <= bounds.s.upper)
                self.assertAlmostEqual(sum(y[:-1]), 1.)
                result = ev.evaluate_allocation(y)
                self.assertEqual((result.feasible, result.score, result.violation),
                                 (run["search_feasible"], run["search_bob_rate"], run["violation"]))
                self.assertEqual(result.metrics["dep_min"], run["search_dep"])

    def test_feasibility_first_history(self):
        for run in self.results.values():
            previous = None
            for row in run["history"]:
                self.assertEqual(row["gbest_feasible"], row["gbest_violation"] == 0.)
                if previous is not None:
                    # Uu tien V nho hon, sau do moi so sanh R_b.
                    self.assertLessEqual(row["gbest_violation"], previous["gbest_violation"])
                    if row["gbest_violation"] == previous["gbest_violation"]:
                        self.assertGreaterEqual(row["gbest_score"], previous["gbest_score"])
                previous = row

    def test_reject_wrong_evaluator_seed_and_method(self):
        ev = self.ev
        legacy = Legacy(ev.rt, ev.c, ev.layout, ev.bank, ev.order, ev.case)
        with self.assertRaises(ValueError):
            run_pso(legacy, 101, "short")
        with patch.object(ev, "bank", type("TestBank", (), {"role": "test"})()):
            with self.assertRaises(ValueError):
                run_pso(ev, 101, "short")
        for seed, method in ((7, "short"), (101, "other")):
            with self.assertRaises(ValueError):
                run_pso(ev, seed, method)

    def test_checkpoint_roundtrip_and_tampering(self):
        with TemporaryDirectory() as folder:
            path = Path(folder).resolve() / "group.json.gz"
            key = "expected"
            digest = _save(path, key, [{"n": 150}])
            self.assertEqual(load_group(path, key), ([{"n": 150}], digest))
            with self.assertRaises(ValueError):
                load_group(path, "different")
            data = gzip.decompress(path.read_bytes()).replace(b"150", b"151")
            path.write_bytes(gzip.compress(data))
            with self.assertRaises(ValueError):
                load_group(path, key)

    def test_resume_preserves_frozen_search_and_audit(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path, audit = root / "group.gz", root / "audit.gz"
            digest = _save(path, "job", [1])
            _save(audit, digest, [2])
            with patch("ao_sca.pso_baseline.search_group") as search, \
                    patch("ao_sca.pso_baseline.audit_group") as assess:
                self.assertTrue(run_group((None, path, "job", None)))
                self.assertTrue(run_group((None, path, "job", audit)))
                search.assert_not_called()
                assess.assert_not_called()
                # Neu nghiem luu thay doi thi ket qua kiem dinh cu khong con hop le.
                _save(path, "job", [3])
                with self.assertRaises(ValueError):
                    run_group((None, path, "job", audit))

    def test_no_best_seed_and_no_missing_seed(self):
        # So lieu gia lap: luot co R_b cao nhat truot va phai bi loai khoi trung binh.
        rows = [dict(seed=s, passed=(s != 202), rb_test=v, seconds_total=.3, search_feasible=True,
                     budget=150, failed="" if s != 202 else "dep|public_qos")
                for s, v in zip(SEEDS, (3., 8., 5.))]
        case = _case({}, rows)
        self.assertEqual(case["passed"], 2)
        self.assertEqual(case["mean_rb_pass"], 4.)
        self.assertAlmostEqual(case["std_rb_pass"], 2.**.5)
        stats = _stats([case], rows)
        self.assertEqual((stats["passed"], stats["attempts"], stats["cases_all_pass"]), (2, 3, 0))
        self.assertEqual(stats["failed_checks"], {"dep": 1, "public_qos": 1})
        with self.assertRaises(ValueError):
            _case({}, rows[:2])
        with self.assertRaises(ValueError):
            _case({}, [rows[0], rows[1], rows[1]])
        rows[0]["passed"] = False
        self.assertIsNone(_case({}, rows)["std_rb_pass"])
        rows[2]["passed"] = False
        self.assertIsNone(_case({}, rows)["mean_rb_pass"])
        for row in rows:
            row["passed"] = None
        self.assertIsNone(_case({}, rows)["passed"])

    def test_report_separates_qos_target_from_actual_rates(self):
        ev = self.ev
        row = dict(order=ev.order.tolist(), bounds=ev.domain.array().tolist(), search_key=ev.bank.key)
        run = self.results["full"]
        actual = ev.evaluate_allocation(run["allocation"])
        self.assertTrue(actual.feasible)
        trial = _trial({}, row, run, None)
        self.assertEqual(json.loads(trial["qos_target_sic"]), ev.qos_target.tolist())
        self.assertEqual(json.loads(trial["search_rates_sic"]), actual.metrics["public_rates_sic"])
        # Khi chua co gbest kha thi, khong dung nguong QoS thay cho toc do.
        missed = dict(run, search_feasible=False, history=[dict(gbest_public_rates_sic=None)])
        self.assertIsNone(_trial({}, row, missed, None)["search_rates_sic"])

    def test_mixed_audit_identity_is_rejected(self):
        run = self.results["short"]
        row = dict(layout_id=run["layout_id"], k=run["k"], case=self.ev.case,
                   order=run["order"], search_key=run["search_entropy"])
        # Chi tao ban ghi de kiem tra ghep cap, khong sinh kenh test trong kiem thu.
        score = dict(run, role="test", samples=100000, entropy=[9])
        _check_pair(row, run, score)
        for change in (dict(seed=303), dict(allocation=[]), dict(role="search"),
                       dict(entropy=row["search_key"]), dict(samples=10000), dict(order=[])):
            with self.assertRaises(ValueError):
                _check_pair(row, run, dict(score, **change))
