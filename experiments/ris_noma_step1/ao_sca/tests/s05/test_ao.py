"""Kiem thu vong AO voi bo tri phat trien va mau tim kiem."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ao_sca.ao import Settings, solve_ao
from ao_sca.brent import solve_fixed_m
from ao_sca.evaluator import Evaluator
from ao_sca.initializer import Start, initialize
from ao_sca.run_s05 import _case_row, _round_rows, _summary
from ao_sca.sca import solve_fixed_s
from physics_update.v2.scenario import open_runtime, screen, search_context

ROOT = Path(__file__).resolve().parents[5]


class TestAO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Khong dung 40 bo tri kiem thu de xay dung bai kiem tra.
        cls.rt = open_runtime(ROOT)
        record = screen(cls.rt, 40000, range(2, 7))
        cls.contexts = {k: search_context(cls.rt, record, k) for k in range(2, 7)}

    def problem(self, k=3, power=35., xi=.85):
        case = dict(case_index=0, power_dbm=power, xi=xi)
        return Evaluator(self.rt, *self.contexts[k], case)

    def test_first_round_exactly_reproduces_s04(self):
        for k in self.contexts:
            with self.subTest(k=k):
                ev = self.problem(k)
                start = initialize(ev)
                sca = solve_fixed_s(ev, start.allocation)
                brent = solve_fixed_m(ev, sca.allocation)
                result = solve_ao(ev, Settings(max_rounds=1))
                self.assertEqual(result.stop, "iteration_limit")
                self.assertEqual(result.start, start)
                self.assertEqual(result.first, brent)
                self.assertEqual(result.last, brent)
                self.assertEqual(result.evaluations, start.evaluations + sca.evaluations + brent.evaluations)

    def test_replay_every_block_with_s01(self):
        # Lap lai ca nghiem sau SCA tu cac m moi va s truoc buoc Brent.
        for k in self.contexts:
            for power, xi in ((30., .75), (40., .95)):
                with self.subTest(k=k, power=power, xi=xi):
                    ev = self.problem(k, power, xi)
                    order = ev.order.copy()
                    result = solve_ao(ev)
                    self.assertTrue(result.found)
                    self.assertLessEqual(len(result.trace), Settings().max_rounds)
                    y = result.start.allocation
                    for index, step in enumerate(result.trace, 1):
                        z = step["allocation"]
                        points = (y, (*z[:-1], y[-1]), z)
                        values = [ev.evaluate_allocation(p) for p in points]
                        self.assertTrue(all(v.feasible and v.violation == 0. for v in values))
                        scores = [v.score for v in values]
                        self.assertEqual(scores, sorted(scores))
                        self.assertEqual(scores, [step["rb_before"], step["rb_sca"], step["rb_after"]])
                        self.assertEqual(step["iteration"], index)
                        self.assertEqual(step["gain"], scores[-1] - scores[0])
                        self.assertEqual(step["max_change"], np.max(np.abs(np.subtract(z, y))))
                        self.assertGreaterEqual(step["dep"], ev.dep_target)
                        self.assertLessEqual(step["outage"], ev.outage_max)
                        self.assertEqual(step["alpha"] > 0., z[-1] != y[-1])
                        y = z
                    self.assertEqual(y, result.allocation)
                    self.assertEqual(result.outcome, ev.evaluate_allocation(y))
                    np.testing.assert_array_equal(order, ev.order)

    def test_single_initialization_and_exact_cost(self):
        ev = self.problem(6, 30., .75)
        # Kiem tra moi vong truyen dung nghiem cuoi cua vong truoc.
        with patch("ao_sca.ao.initialize", wraps=initialize) as init, \
                patch("ao_sca.ao.solve_fixed_s", wraps=solve_fixed_s) as sca, \
                patch("ao_sca.ao.solve_fixed_m", wraps=solve_fixed_m) as brent, \
                patch.object(ev, "evaluate_allocation", wraps=ev.evaluate_allocation) as evaluate, \
                patch.object(ev, "assess", side_effect=AssertionError("test access")), \
                patch.object(ev, "for_test", side_effect=AssertionError("test access")):
            result = solve_ao(ev)
        init.assert_called_once_with(ev)
        self.assertEqual(sca.call_count, len(result.trace))
        self.assertEqual(brent.call_count, len(result.trace))
        self.assertEqual(result.evaluations, evaluate.call_count)
        self.assertEqual(result.derivative_calls, sum(t["derivative_calls"] for t in result.trace))
        self.assertGreater(result.derivative_calls, 0)
        y = result.start.allocation
        for step, a, b in zip(result.trace, sca.call_args_list, brent.call_args_list):
            self.assertIs(a.args[0], ev)
            self.assertIs(b.args[0], ev)
            self.assertEqual(a.args[1], y)
            self.assertEqual(b.args[1], (*step["allocation"][:-1], y[-1]))
            y = step["allocation"]

    def test_no_update_keeps_previous_feasible_solution(self):
        ev = self.problem(3, 40.)
        result = solve_ao(ev)
        self.assertEqual(result.stop, "no_update")
        self.assertEqual(result.trace[-1]["gain"], 0.)
        self.assertEqual(result.trace[-1]["max_change"], 0.)
        self.assertEqual(result.trace[-2]["allocation"], result.allocation)

    def test_both_stopping_criteria_are_required(self):
        ev = self.problem(2, 30., .75)
        # Tach hai dieu kien dung bang cach dat mot nguong rong va mot nguong bang 0.
        for a, b in ((0., 1.), (10., 0.)):
            result = solve_ao(ev, Settings(max_rounds=1, rate_tol=a, allocation_tol=b))
            self.assertEqual(result.stop, "iteration_limit")
        loose = solve_ao(ev, Settings(rate_tol=10., allocation_tol=1.))
        self.assertEqual(loose.stop, "tolerance")
        self.assertEqual(len(loose.trace), 1)
        self.assertEqual(loose.last, loose.first)

    def test_sca_can_improve_again_after_brent(self):
        ev = self.problem(6, 30., .75)
        result = solve_ao(ev)
        self.assertGreater(result.trace[1]["rb_sca"], result.first.outcome.score)
        self.assertGreater(result.outcome.score, result.first.outcome.score)
        self.assertEqual(result, solve_ao(ev))

    def test_no_start_skips_both_solvers(self):
        ev = self.problem()
        empty = Start(None, None, (dict(evaluated=True),), 5)
        with patch("ao_sca.ao.initialize", return_value=empty), \
                patch("ao_sca.ao.solve_fixed_s") as sca, patch("ao_sca.ao.solve_fixed_m") as brent:
            result = solve_ao(ev)
        sca.assert_not_called()
        brent.assert_not_called()
        self.assertFalse(result.found)
        self.assertIsNone(result.allocation)
        self.assertIsNone(result.outcome)
        self.assertEqual(result.stop, "no_start")
        self.assertEqual(result.trace, ())
        self.assertEqual(result.evaluations, 1)
        self.assertEqual(result.derivative_calls, 0)

    def test_inconsistent_inner_result_is_rejected(self):
        ev = self.problem()
        start = initialize(ev)
        sca = solve_fixed_s(ev, start.allocation)
        # Gia lap mot khoi SCA tra ve s khac s dau vao hoac diem khong kha thi.
        changed = (*sca.allocation[:-1], .9 * sca.allocation[-1])
        low = ev.domain.mb.lower
        bad = (low, *((1.-low)/ev.k for _ in range(ev.k)), sca.allocation[-1])
        for y in (changed, bad):
            corrupted = replace(sca, allocation=y, outcome=ev.evaluate_allocation(y))
            with patch("ao_sca.ao.solve_fixed_s", return_value=corrupted):
                with self.assertRaises(ArithmeticError):
                    solve_ao(ev)

    def test_invalid_settings_and_test_access(self):
        for kw in (dict(max_rounds=0), dict(max_rounds=True), dict(rate_tol=-1.),
                   dict(rate_tol=np.nan), dict(rate_tol=np.inf), dict(allocation_tol=-1.),
                   dict(allocation_tol=np.nan), dict(allocation_tol=1.1)):
            with self.assertRaises(ValueError):
                Settings(**kw)
        with self.assertRaises(TypeError):
            Settings(brent=None)
        ev = self.problem()
        ev.bank = replace(ev.bank, role="test")
        with patch("ao_sca.ao.initialize") as init, self.assertRaises(ValueError):
            solve_ao(ev)
        init.assert_not_called()

    def test_report_counts_and_paired_rates(self):
        # Du lieu gia lap chi dung de kiem tra thong ke, gom ca ca khong co diem dau.
        base = dict(part="sampled", layout_id=40000, k=2, case=dict(case_index=0),
                    init_evaluations=1, sca_evaluations=0, brent_evaluations=0, evaluations=1,
                    rate_calls=0, derivative_calls=0, seconds_total=0., found=False, stop="no_start",
                    rounds=0, trace=[])
        rows = [base]
        for ok1, ok2 in ((True, True), (True, False), (False, True), (False, False)):
            first = dict(passed=ok1, bob_rate=3. if ok2 else 7., failed=[] if ok1 else ["dep"])
            last = dict(passed=ok2, bob_rate=4. if ok1 else 8., failed=[] if ok2 else ["public_qos"])
            rows.append(dict(base, found=True, stop="no_update", rounds=2, rb_initial=3.,
                             rb_search=4., initial_audit=first, audit=last))
        stats = _summary(rows, True)
        self.assertEqual((stats["cases"], stats["no_start"], stats["audited"]), (5, 1, 4))
        self.assertEqual((stats["passed"], stats["lost"], stats["gained"]), (2, 1, 1))
        self.assertEqual((stats["paired"], stats["paired_gain"]), (1, 1.))
        self.assertEqual(stats["failed_checks"], {"public_qos": 2})
        self.assertNotIn("passed", _summary([base], False))
        self.assertIsNone(_case_row(base)["rb_test_s05"])
        self.assertEqual(list(_round_rows([base])), [])
