"""Kiem thu S04 tren bo tri phat trien, khong mo tap kiem dinh."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize_scalar

from ao_sca.brent import Settings, _proposal, _rate_derivative, solve_fixed_m
from ao_sca.evaluator import Evaluator
from ao_sca.initializer import initialize
from ao_sca.sca import solve_fixed_s
from physics_update.radio import Interval
from physics_update.v2.radio import powers
from physics_update.v2.scenario import open_runtime, screen, search_context

ROOT = Path(__file__).resolve().parents[5]


def direct_rate(ev, mb, s):
    # Tinh SINR tu cong suat goc, doc lap voi cach rut gon dao ham.
    p = powers(ev.state, s)
    signal = p["pa_nominal_w"] * p["rho2"] * ev.g[:, 0]
    noise = p["rho2"] * ev.noise[:, 0] + ev.rx[0]
    return float(np.log2(1. + mb * signal / (ev.kappa2 * signal + noise)).mean())


class TestBrent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = open_runtime(ROOT)
        record = screen(cls.rt, 40000, range(2, 7))
        cls.contexts = {k: search_context(cls.rt, record, k) for k in range(2, 7)}

    def problem(self, k=3, xi=.85, power=35.):
        case = dict(case_index=0, power_dbm=power, xi=xi)
        ev = Evaluator(self.rt, *self.contexts[k], case)
        init = initialize(ev)
        self.assertTrue(init.found)
        return ev, solve_fixed_s(ev, init.allocation)

    def test_derivative_matches_independent_finite_differences(self):
        ev, sca = self.problem(6, .75, 30.)
        mb = sca.allocation[0]
        for s in (.015, .07, .23, .45):
            with self.subTest(s=s):
                h = 1.e-5
                numerical = (direct_rate(ev, mb, s+h) - direct_rate(ev, mb, s-h)) / (2*h)
                self.assertAlmostEqual(_rate_derivative(ev, mb, s), numerical,
                                       delta=2.e-10 + 1.e-6 * abs(numerical))

    def test_interior_root_and_rate_maximum(self):
        ev, sca = self.problem(4, .85, 30.)
        mb = sca.allocation[0]
        lo, hi = ev.domain.s.lower, ev.domain.s.upper
        with patch("ao_sca.brent._rate_derivative", wraps=_rate_derivative) as calc:
            proposal = _proposal(ev, mb, Settings())
            self.assertEqual(proposal.derivative_calls, calc.call_count)
        self.assertEqual(proposal.mode, "brent")
        self.assertGreater(proposal.slope_lower, 0.)
        self.assertLess(proposal.slope_upper, 0.)
        self.assertLess(abs(proposal.slope_at_s), 1.e-12)
        # Doi chieu voi phep toi uu truc tiep, chua ap cac rang buoc ngoai khoang.
        check = minimize_scalar(lambda s: -direct_rate(ev, mb, s), bounds=(lo, hi),
                                method="bounded", options={"xatol": 1.e-10})
        self.assertTrue(check.success)
        self.assertAlmostEqual(direct_rate(ev, mb, proposal.s), -check.fun, delta=2.e-13)
        slopes = [_rate_derivative(ev, mb, s) for s in np.linspace(lo, hi, 25)]
        self.assertTrue(np.all(np.diff(slopes) < 0.))

    def test_upper_bound_is_used_exactly(self):
        ev, sca = self.problem(2, .85, 40.)
        with patch("ao_sca.brent.brentq", side_effect=AssertionError("no root needed")):
            result = solve_fixed_m(ev, sca.allocation)
        self.assertEqual(result.proposal.mode, "upper")
        self.assertEqual(result.allocation[-1], ev.domain.s.upper)
        self.assertEqual(result.proposal.derivative_calls, 2)
        self.assertTrue(result.accepted)

    def test_lower_bound_and_singleton(self):
        ev, sca = self.problem(2, .95, 30.)
        mb = sca.allocation[0]
        # Chi giu doan giam cua R_b de kiem tra can duoi va khoang mot diem.
        ev.domain = replace(ev.domain, s=Interval(.3, .4))
        proposal = _proposal(ev, mb, Settings())
        self.assertEqual((proposal.mode, proposal.s), ("lower", .3))
        s = sca.allocation[-1]
        ev.domain = replace(ev.domain, s=Interval(s, s))
        result = solve_fixed_m(ev, sca.allocation)
        self.assertEqual(result.proposal.mode, "singleton")
        self.assertEqual(result.proposal.derivative_calls, 1)
        self.assertEqual(result.evaluations, 1)
        self.assertEqual(result.allocation, sca.allocation)
        self.assertFalse(result.accepted)

    def test_fixed_shares_and_all_constraints_for_every_k(self):
        for k in self.contexts:
            for power, xi in ((30., .95), (35., .85), (40., .75)):
                with self.subTest(k=k, power=power, xi=xi):
                    ev, sca = self.problem(k, xi, power)
                    y = np.array(sca.allocation)
                    y.setflags(write=False)
                    order = ev.order.copy()
                    with patch.object(ev, "assess", side_effect=AssertionError("test access")), \
                            patch.object(ev, "evaluate_allocation", wraps=ev.evaluate_allocation) as score:
                        result = solve_fixed_m(ev, y)
                        self.assertEqual(result.evaluations, score.call_count)
                    np.testing.assert_array_equal(order, ev.order)
                    self.assertEqual(result.allocation[:-1], sca.allocation[:-1])
                    self.assertEqual(ev.evaluate_allocation(result.allocation), result.outcome)
                    self.assertTrue(result.outcome.feasible)
                    self.assertGreaterEqual(result.outcome.score, sca.outcome.score)
                    self.assertEqual(result.accepted, result.outcome.score > sca.outcome.score)
                    for trial in result.trace:
                        self.assertTrue(ev.domain.s.lower <= trial["s"] <= ev.domain.s.upper)
                        actual = ev.evaluate_allocation([*y[:-1], trial["s"]])
                        self.assertEqual(trial["rb"], actual.score)
                        self.assertEqual(trial["violation"], actual.violation)
                        if trial["accepted"]:
                            self.assertEqual(trial["failed"], [])
                            self.assertGreater(trial["rb"], sca.outcome.score)

    def test_dep_backtracking_and_budget(self):
        ev, sca = self.problem(2, .75, 30.)
        # Tao muc DEP giua diem dau va ung vien Brent de bat buoc thu ngan buoc.
        proposal = _proposal(ev, sca.allocation[0], Settings())
        point = ev.evaluate_allocation([*sca.allocation[:-1], proposal.s])
        self.assertLess(point.metrics["dep_min"], sca.outcome.metrics["dep_min"])
        ev.dep_target = (point.metrics["dep_min"] + sca.outcome.metrics["dep_min"]) / 2
        limited = solve_fixed_m(ev, sca.allocation, Settings(max_backtracks=0))
        self.assertEqual(limited.stop, "backtrack_limit")
        self.assertEqual(limited.trace[0]["failed"], ["dep"])
        self.assertEqual(limited.evaluations, 2)
        self.assertEqual(limited.allocation, sca.allocation)
        result = solve_fixed_m(ev, sca.allocation)
        self.assertTrue(result.accepted)
        self.assertLess(result.trace[-1]["alpha"], 1.)
        self.assertGreaterEqual(result.outcome.metrics["dep_min"], ev.dep_target)
        self.assertGreater(result.outcome.score, sca.outcome.score)

    def test_reject_qos_or_outage_violations(self):
        ev, sca = self.problem(3, .85, 40.)
        original = ev._search_metrics
        for failure in ("public_qos", "bob_outage"):
            # Mo phong truong hop moi buoc di chuyen deu lam hong mot rang buoc.
            def constrained(y, p):
                rb, rates, outage, sic = original(y, p)
                if y[-1] != sca.allocation[-1]:
                    if failure == "public_qos":
                        rates[0] = np.nextafter(ev.qos_target[0], 0.)
                    else:
                        outage = ev.outage_max + .01
                return rb, rates, outage, sic

            with self.subTest(failure=failure), patch.object(ev, "_search_metrics", constrained):
                result = solve_fixed_m(ev, sca.allocation, Settings(max_backtracks=2))
                self.assertFalse(result.accepted)
                self.assertEqual(result.allocation, sca.allocation)
                self.assertEqual(result.evaluations, 4)
                self.assertTrue(all(failure in row["failed"] for row in result.trace))

    def test_repeatability_and_no_update_at_optimum(self):
        ev, sca = self.problem(3, .85, 40.)
        result = solve_fixed_m(ev, sca.allocation)
        self.assertEqual(result, solve_fixed_m(ev, sca.allocation))
        self.assertTrue(result.accepted)
        again = solve_fixed_m(ev, result.allocation)
        self.assertEqual(again.stop, "unchanged")
        self.assertEqual(again.allocation, result.allocation)

    def test_infeasible_input_and_test_bank_are_rejected(self):
        ev, sca = self.problem(2)
        low = ev.domain.mb.lower
        with self.assertRaises(ValueError):
            solve_fixed_m(ev, [low, (1.-low)/2, (1.-low)/2, sca.allocation[-1]])
        ev.bank = replace(ev.bank, role="test")
        with self.assertRaises(ValueError):
            solve_fixed_m(ev, sca.allocation)

    def test_bad_settings_and_nonfinite_slope(self):
        for kwargs in (dict(max_backtracks=-1), dict(max_backtracks=1.5), dict(shrink=1.),
                       dict(shrink=0.), dict(xtol=0.), dict(xtol=np.nan)):
            with self.assertRaises(ValueError):
                Settings(**kwargs)
        ev, sca = self.problem()
        with patch("ao_sca.brent._rate_derivative", return_value=np.nan):
            with self.assertRaises(ArithmeticError):
                solve_fixed_m(ev, sca.allocation)
