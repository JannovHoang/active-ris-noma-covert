"""Kiem thu khoi tao bang mau tim kiem, khong can mo hinh hoc may."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ao_sca.evaluator import Evaluator
from ao_sca.initializer import (MAX_HALVINGS, S_FRACTIONS, _public_shares,
                                fixed_s, initialize, outage_cutoff)
from physics_update.v2.radio import powers
from physics_update.v2.scenario import open_runtime, screen, search_context

ROOT = Path(__file__).resolve().parents[5]


class TestCutoff(unittest.TestCase):
    def test_outage_threshold_including_ties(self):
        # Duyet truc tiep de kiem tra chi so thong ke thu tu va dau <.
        for values, limit in (([1, 2, 2, 4, 6], .2), ([0, 0, 1], .1),
                              ([5, 4, 3], 0.), (np.arange(100), .29),
                              (np.arange(10_000), .1)):
            u = np.asarray(values)
            q = outage_cutoff(u, limit)
            self.assertLessEqual(np.mean(u < q), limit)
            self.assertGreater(np.mean(u < np.nextafter(q, np.inf)), limit)

    def test_invalid_cutoff_inputs(self):
        for u, limit in (([], .1), ([1., np.nan], .1), ([1.], 1.), ([-1.], .1)):
            with self.assertRaises(ValueError):
                outage_cutoff(u, limit)


class TestInitializer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Bo tri nay dung de thu giao dien, tach khoi cac ma kiem thu 60000+.
        cls.rt = open_runtime(ROOT)
        counts = range(2, 7)
        record = screen(cls.rt, 40000, counts)
        cls.contexts = {k: search_context(cls.rt, record, k) for k in counts}

    def evaluator(self, k=3, xi=.85, power=35.):
        case = dict(case_index=0, power_dbm=power, xi=xi)
        return Evaluator(self.rt, *self.contexts[k], case)

    def test_weakest_receiver_per_sample(self):
        ev = self.evaluator(6)
        ch = fixed_s(ev, ev.domain.s.map(.5))
        p = powers(ev.state, ch.s)
        u = p["pa_nominal_w"] * p["rho2"] * ev.g / (p["rho2"] * ev.noise + ev.rx)
        for j in range(ev.k):
            expected = np.min(np.column_stack((u[:, 0], u[:, j+1:])), axis=1)
            np.testing.assert_allclose(ch.weakest[j], expected, rtol=1e-13, atol=0.)
        np.testing.assert_allclose(ch.bob, u[:, 0], rtol=1e-13, atol=0.)
        self.assertEqual(ch.cutoff, np.sort(ch.bob)[1000])

    def test_all_k_and_extreme_operating_points(self):
        for k in self.contexts:
            for power, xi in ((30., .95), (35., .85), (40., .75)):
                with self.subTest(k=k, power=power, xi=xi):
                    ev = self.evaluator(k, xi, power)
                    r = initialize(ev)
                    self.assertTrue(r.found)
                    self.assertTrue(r.outcome.feasible)
                    self.assertEqual(r.outcome.violation, 0.)
                    y = np.asarray(r.allocation)
                    self.assertEqual(y.size, k + 2)
                    self.assertAlmostEqual(y[:-1].sum(), 1.)
                    self.assertEqual(r.outcome, ev.evaluate_allocation(y))
                    self.assertGreaterEqual(r.outcome.metrics["dep_min"], xi + .01)
                    # Doi chieu lai SINR truc tiep tren cung tap mau.
                    _, rates, outage, sic = ev._direct_metrics(y, powers(ev.state, y[-1]))
                    self.assertTrue(sic)
                    self.assertTrue(np.all(rates >= ev.qos_target))
                    self.assertLessEqual(outage, ev.outage_max)
                    self.assertEqual(r.attempts[-1]["reason"], "accepted")

    def test_public_shares_mapped_back_to_user_ids(self):
        ev = self.evaluator(5)
        # Doi ten nguoi dung nhung giu nguyen cac cot theo thu tu SIC.
        ch = fixed_s(ev, .15)
        first, _, _ = _public_shares(ev, ch, .15)
        old_order = ev.order.copy()
        ev.order = np.roll(old_order, 1)
        other, _, _ = _public_shares(ev, ch, .15)
        np.testing.assert_array_equal(first[old_order], other[ev.order])
        self.assertAlmostEqual(first.sum(), .85)

    def test_repeatable_and_no_test_access(self):
        ev = self.evaluator()
        original = ev.domain.array()
        with patch.object(ev, "assess", side_effect=AssertionError("test access")):
            self.assertEqual(initialize(ev), initialize(ev))
        np.testing.assert_array_equal(ev.domain.array(), original)
        ev.bank = replace(ev.bank, role="test")
        with self.assertRaises(ValueError):
            initialize(ev)
        with self.assertRaises(ValueError):
            fixed_s(ev, .1)

    def test_dep_backoff_and_cost(self):
        ev = self.evaluator(2, .95)
        with patch.object(ev, "evaluate_allocation", wraps=ev.evaluate_allocation) as seen:
            r = initialize(ev)
        self.assertTrue(r.found)
        self.assertEqual(r.evaluations, seen.call_count)
        self.assertGreater(r.rate_calls, 0)
        self.assertEqual(r.attempts[0]["reason"], "dep")
        self.assertLess(r.allocation[0], r.attempts[0]["mb"])

    def test_fallback_to_another_ris_share(self):
        ev = self.evaluator()
        # Gia lap kenh Bob bang 0 chi tai gia tri s thu nhat.
        first = ev.domain.s.map(S_FRACTIONS[0])
        def simulated(model, s):
            ch = fixed_s(model, s)
            return replace(ch, cutoff=0.) if s == first else ch
        with patch("ao_sca.initializer.fixed_s", side_effect=simulated):
            r = initialize(ev)
        self.assertTrue(r.found)
        self.assertEqual(r.attempts[0]["reason"], "zero_cutoff")
        self.assertNotEqual(r.allocation[-1], first)

    def test_no_candidate_on_insufficient_public_budget(self):
        ev = self.evaluator(3)
        # Khong du cong suat de dat QoS, khong duoc tra nghiem vi pham.
        ev.qos_target = np.full(ev.k, 100.)
        r = initialize(ev)
        self.assertFalse(r.found)
        self.assertIsNone(r.outcome)
        self.assertEqual(r.evaluations, 0)
        self.assertEqual({a["reason"] for a in r.attempts}, {"qos_budget"})

    def test_exhausted_search_is_not_a_feasible_start(self):
        ev = self.evaluator(2)
        # Buoc moi ung vien truot DEP de thu nhanh that bai co gioi han.
        ev.dep_target = 1.01
        r = initialize(ev)
        self.assertFalse(r.found)
        self.assertIsNone(r.allocation)
        self.assertLessEqual(len(r.attempts), len(S_FRACTIONS) * (MAX_HALVINGS + 2))
        self.assertGreater(r.evaluations, 0)
        self.assertTrue(all(a["reason"] != "accepted" for a in r.attempts))
