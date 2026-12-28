"""Kiem tra SCA voi s co dinh, chi dung mau tim kiem."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

from ao_sca.evaluator import Evaluator
from ao_sca.initializer import fixed_s, initialize
from ao_sca.sca import Settings, _allocation, _proposal, _qos_cap, _tails, solve_fixed_s
from physics_update.v2.scenario import open_runtime, screen, search_context

ROOT = Path(__file__).resolve().parents[5]


def independent_problem(ev, ch, anchor):
    """Dung truc tiep cac ham log2 de doi chieu bai toan con, chua xet DEP."""
    u = ch.weakest
    base = anchor[1:]
    log_base = np.log2(1. + (base[:, None] + ev.kappa2) * u).mean(axis=1)
    tangent = (u / (1. + (base[:, None] + ev.kappa2) * u)).mean(axis=1) / np.log(2.)
    c = ev.kappa2 + 1. / ch.cutoff

    def constraints(v):
        # Trien khai theo hieu hai log, khong goi ham tinh can cua S03.
        before = np.r_[1., v[:-1]]
        log_total = np.log2(1. + (before[:, None] + ev.kappa2) * u).mean(axis=1)
        qos = log_total - log_base - tangent * (v - base) - ev.qos_target
        sic = before - v - ev.t_public * (v + c)
        return np.r_[before - v, qos, sic, v[-1] - ev.t_bob * c]

    def jacobian(v):
        before = np.r_[1., v[:-1]]
        slope = (u / (1. + (before[:, None] + ev.kappa2) * u)).mean(axis=1) / np.log(2.)
        unit = np.eye(ev.k)
        shift = np.eye(ev.k, k=-1)
        return np.vstack((shift - unit, slope[:, None] * shift - np.diag(tangent),
                          shift - np.diag(1. + ev.t_public), unit[-1]))

    # SLSQP chi dung trong kiem thu de doi chieu gia tri m_b cua mot buoc.
    result = minimize(lambda v: -v[-1], base, jac=lambda v: -np.eye(ev.k)[-1],
                      bounds=[(0., 1.)] * (ev.k - 1) + [(ev.domain.mb.lower, ev.domain.mb.upper)],
                      constraints={"type": "ineq", "fun": constraints, "jac": jacobian},
                      method="SLSQP", options={"ftol": 1.e-10, "maxiter": 100})
    if not result.success:
        raise AssertionError(result.message)
    return result.x[-1], constraints


class TestSCA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Dung bo tri phat trien, tach khoi bo tri kiem thu tu 60000.
        cls.rt = open_runtime(ROOT)
        record = screen(cls.rt, 40000, range(2, 7))
        cls.contexts = {k: search_context(cls.rt, record, k) for k in range(2, 7)}

    def problem(self, k=3, xi=.85, power=35.):
        case = dict(case_index=0, power_dbm=power, xi=xi)
        ev = Evaluator(self.rt, *self.contexts[k], case)
        init = initialize(ev)
        self.assertTrue(init.found)
        return ev, np.array(init.allocation)

    def test_tail_mapping_by_sic_order(self):
        y = np.array([.2, .3, .1, .4, .13])
        order = np.array([2, 0, 1])
        x = _tails(y, order)
        np.testing.assert_allclose(x, [1., .6, .3, .2])
        np.testing.assert_allclose(_allocation(x, order, y[-1]), y)

    def test_tangent_touches_rate_and_minorizes_elsewhere(self):
        ev, y = self.problem(6)
        ch = fixed_s(ev, y[-1])
        x = _tails(y, ev.order)
        for j, u in enumerate(ch.weakest):
            a = x[j + 1]
            cap = _qos_cap(x[j], a, u, ev.kappa2, ev.qos_target[j])
            slope = (u / (1. + (a + ev.kappa2) * u)).mean() / np.log(2.)
            # Tai diem tiep xuc gia tri xap xi bang toc do thuc.
            for value in (a, .5 * a, .5 * (a + x[j])):
                rate = np.log2(1. + (x[j] - value) * u / (1. + (value + ev.kappa2) * u)).mean()
                bound = ev.qos_target[j] + slope * (cap - value)
                self.assertLessEqual(bound, rate + 1.e-12)
                if value == a:
                    self.assertAlmostEqual(rate, bound, places=12)

    def test_convex_step_matches_independent_solver(self):
        for k in self.contexts:
            ev, y = self.problem(k)
            ch = fixed_s(ev, y[-1])
            x = _tails(y, ev.order)
            z = _proposal(ev, ch, x)
            optimum, constraints = independent_problem(ev, ch, x)
            with self.subTest(k=k):
                self.assertGreaterEqual(constraints(z[1:]).min(), -1.e-11)
                self.assertAlmostEqual(z[-1], optimum, delta=1.e-7)
                self.assertGreater(z[-1], x[-1])

    def test_active_outage_limit(self):
        ev, y = self.problem(3)
        # Ha nguong U de gioi han giai ma tro thanh rang buoc chat.
        ch = replace(fixed_s(ev, y[-1]), cutoff=.6)
        x = _tails(y, ev.order)
        z = _proposal(ev, ch, x)
        optimum, constraints = independent_problem(ev, ch, x)
        self.assertAlmostEqual(z[-1], optimum, delta=1.e-7)
        self.assertGreaterEqual(constraints(z[1:]).min(), -1.e-11)
        slack = z[:-1] - z[1:] - ev.t_public * (z[1:] + ev.kappa2 + 1. / ch.cutoff)
        self.assertAlmostEqual(slack.min(), 0., places=12)

    def test_every_accepted_step_passes_s01(self):
        for k in self.contexts:
            for power, xi in ((30., .95), (35., .85), (40., .75)):
                with self.subTest(k=k, power=power, xi=xi):
                    ev, y = self.problem(k, xi, power)
                    old = y.copy()
                    before = ev.evaluate_allocation(y).score
                    with patch.object(ev, "assess", side_effect=AssertionError("test access")):
                        result = solve_fixed_s(ev, y)
                    np.testing.assert_array_equal(old, y)
                    self.assertGreater(result.updates, 0)
                    for step in result.trace:
                        if not step["accepted"]:
                            continue
                        a = step["allocation"]
                        self.assertEqual(a[-1], old[-1])
                        check = ev.evaluate_allocation(a)
                        self.assertEqual(check.violation, 0.)
                        self.assertGreater(check.score, before)
                        self.assertGreaterEqual(check.metrics["dep_min"], ev.dep_target)
                        before = check.score
                    self.assertEqual(before, result.outcome.score)
                    self.assertEqual(result.outcome, ev.evaluate_allocation(result.allocation))
                    self.assertEqual(result.evaluations, 1 + sum(len(s["trials"]) for s in result.trace))

    def test_dep_backtracking(self):
        ev, y = self.problem(2, .95)
        first = solve_fixed_s(ev, y).trace[0]
        self.assertLess(first["trials"][0]["dep"], ev.dep_target)
        self.assertTrue(first["accepted"])
        self.assertLess(first["alpha"], 1.)
        self.assertGreaterEqual(first["trials"][-1]["dep"], ev.dep_target)

    def test_no_acceptable_step_keeps_initial_point(self):
        ev, y = self.problem(2, .95)
        result = solve_fixed_s(ev, y, Settings(max_backtracks=0))
        self.assertEqual(result.stop, "backtrack_limit")
        self.assertEqual(result.updates, 0)
        self.assertEqual(result.evaluations, 2)
        np.testing.assert_array_equal(result.allocation, y)

    def test_iteration_limit_and_repeatability(self):
        ev, y = self.problem()
        limited = Settings(max_iterations=1)
        result = solve_fixed_s(ev, y, limited)
        self.assertEqual(result.stop, "iteration_limit")
        self.assertEqual(result.updates, 1)
        self.assertEqual(solve_fixed_s(ev, y, limited), result)

    def test_reject_invalid_anchor_and_test_bank(self):
        ev, y = self.problem(2)
        low = ev.domain.mb.lower
        with self.assertRaises(ValueError):
            solve_fixed_s(ev, [low, (1.-low)/2, (1.-low)/2, y[-1]])
        ev.bank = replace(ev.bank, role="test")
        with self.assertRaises(ValueError):
            solve_fixed_s(ev, y)

    def test_reject_bad_settings(self):
        for kwargs in (dict(max_iterations=0), dict(max_backtracks=-1), dict(shrink=1.),
                       dict(shrink=0.), dict(mb_tol=np.nan)):
            with self.assertRaises(ValueError):
                Settings(**kwargs)
