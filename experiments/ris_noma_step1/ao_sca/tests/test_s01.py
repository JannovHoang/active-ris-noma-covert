"""Doi chieu cong thuc, hai giao dien tim kiem va kiem dinh doc lap."""
import unittest
from pathlib import Path

import numpy as np

from ao_sca.bounds import allocation_domain, physical_checks
from ao_sca.evaluator import Evaluator
from compact12.testing.design import COUNTS, FIRST, grid
from physics_update.allocations import decode
from physics_update.v2.evaluator import Evaluator as Legacy, empirical_min
from physics_update.v2.radio import powers
from physics_update.v2.scenario import fading, open_runtime, screen, search_context

ROOT = Path(__file__).resolve().parents[4]


class TestS01(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rt = open_runtime(ROOT)
        record = screen(cls.rt, FIRST, COUNTS)
        cls.contexts = {k: search_context(cls.rt, record, k) for k in COUNTS}
        cls.grid = grid()
        # Chon K = 2, 35 dBm, xi = 0.85 de thu hai dau mut cua m_b.
        cls.search = Evaluator(cls.rt, *cls.contexts[2], cls.grid[2][5])
        c, layout, _, _ = cls.contexts[2]
        cls.test_ev = cls.search.for_test(fading(cls.rt, c, layout, "test"))

    def test_chapter_3_and_corners_19_cases(self):
        count = 0
        for k, points in self.grid.items():
            for case in points:
                with self.subTest(k=k, **case):
                    ev = Evaluator(self.rt, *self.contexts[k], case)
                    d, state = ev.domain, ev.state
                    p0, n = state.p0_w, state.n
                    # Tinh doc lap cac can tu thong so Chuong 3.
                    mb_min = .01 * (2. ** .1 - 1.)
                    mb_max = min(.5, 1.01 / 2. ** (k * .2) - .01)
                    s_min = (2. ** .2 - 1.) * 1.e-10 * ev.layout.loss_ru[0] / (n * p0)
                    s_max = min(1. / p0, 1000. * n * (p0 + state.loss_ar * 1.e-10)
                                / (p0 * (state.loss_ar + 1000. * n)))
                    expected = [[mb_min, mb_max], [s_min, s_max]]
                    np.testing.assert_allclose(d.array(), expected, rtol=1e-13, atol=0.)
                    np.testing.assert_array_equal(d.array(), [ev.c["bounds"][i] for i in ("mb", "s")])
                    # Kiem tra ca bon to hop can duoi va can tren.
                    for b in (0., 1.):
                        for r in (0., 1.):
                            z = np.r_[b, np.arange(1, k) / k, r]
                            result = ev.evaluate(z)
                            self.assertTrue(all(result.metrics["physical"].values()))
                            self.assertTrue(np.isfinite(result.violation))
                            # Tai can duoi, m_b hop le ve cong suat nhung d_b = 0.
                            if b == 0.:
                                self.assertFalse(result.metrics["sic"])
                                self.assertEqual(result.metrics["bob_outage"], 1.)
                                self.assertFalse(result.feasible)
                            if b == 1. and k <= 4:
                                self.assertEqual(result.metrics["allocation"][0], .5)
                    count += 1
        self.assertEqual(count, 19)

    def test_strictly_outside_each_bound(self):
        ev = self.search
        d = ev.domain
        for index, interval, key in ((0, d.mb, "mb"), (-1, d.s, "s")):
            # Thu so thuc bieu dien duoc gan nhat nam ngoai moi can.
            for value in (np.nextafter(interval.lower, -np.inf),
                          np.nextafter(interval.upper, np.inf)):
                y = np.array([.25, .4, .35, .1])
                y[index] = value
                y[1] = 1. - y[0] - y[2]
                flags = physical_checks(powers(ev.state, y[-1]), y, d)
                self.assertFalse(flags[key])
                self.assertFalse(ev.evaluate_allocation(y).feasible)

    def test_bad_inputs_and_empty_domain(self):
        ev = self.search
        for y in ([.2, .4, .5, .1], [.2, -.1, .9, .1], [.2, .4, .4, 0.],
                  [.2, .4, .4, 1.], [.2, .4, .4, np.nan]):
            with self.assertRaises(ValueError):
                ev.evaluate_allocation(y)
        # Tang QoS de can tren m_b thap hon can duoi.
        req = dict(ev.c["requirements"], qos_public=[5., 5.])
        with self.assertRaises(ValueError):
            allocation_domain(dict(ev.c, requirements=req), ev.layout)

    def test_z_and_y_have_identical_scores(self):
        rng = np.random.default_rng(154)
        for k, context in self.contexts.items():
            ev = Evaluator(self.rt, *context, self.grid[k][0])
            for z in rng.random((4, k + 1)):
                y = decode(z, ev.order, ev.domain)
                # Do dai giua hai diem cat la ty le trong phan cong suat cong khai.
                np.testing.assert_allclose(y[1:-1][ev.order] / (1. - y[0]),
                                           np.diff(np.r_[0., np.sort(z[1:-1]), 1.]))
                self.assertEqual(ev.evaluate(z), ev.evaluate_allocation(y))

    def test_legacy_same_allocation_same_physics(self):
        for k, context in self.contexts.items():
            old = Legacy(self.rt, *context, self.grid[k][0])
            new = Evaluator(self.rt, *context, self.grid[k][0])
            for z in np.random.default_rng(142).uniform(.05, .95, (3, k + 1)):
                result = old.evaluate(z)
                # Cung z co the cho hai nghiem khac nhau khi doi can. So sanh tren cung y.
                same_y = result.metrics["allocation"]
                current = new.evaluate_allocation(same_y)
                self.assertEqual(result.score, current.score)
                self.assertEqual(result.violation, current.violation)
                for key in result.metrics:
                    self.assertEqual(result.metrics[key], current.metrics[key])
                # Doi chieu nguong gian doan voi giai ma tung buoc tren cung mau.
                y = np.asarray(same_y)
                rb, rates, outage, sic = new._direct_metrics(y, powers(new.state, y[-1]))
                self.assertAlmostEqual(rb, current.score, places=11)
                np.testing.assert_allclose(rates, current.metrics["public_rates_sic"],
                                           rtol=1e-11, atol=1e-14)
                self.assertEqual((outage, sic), (current.metrics["bob_outage"], current.metrics["sic"]))

    def test_audit_uses_closed_endpoints_and_independent_samples(self):
        ev, audit = self.search, self.test_ev
        self.assertNotEqual(ev.bank.key, audit.bank.key)
        self.assertEqual((len(ev.g), len(audit.g)), (10_000, 100_000))
        np.testing.assert_array_equal(ev.order, audit.order)
        self.assertAlmostEqual(ev.dep_target, .86)
        # m_b = 0.5 phai qua kiem tra can khi K = 2.
        half = audit.assess([.5, .25, .25, .1])
        self.assertTrue(half["checks"]["mb"])
        self.assertEqual(half["xi"], .85)
        self.assertEqual(half["checks"]["dep"], half["dep_empirical"] >= .85)
        low = ev.domain.mb.lower
        at_low = audit.assess([low, (1-low)/2, (1-low)/2, .1])
        self.assertTrue(at_low["checks"]["mb"])
        self.assertEqual(at_low["bob_outage"], 1.)
        self.assertFalse(at_low["passed"])

    def test_test_data_cannot_be_used_for_optimization(self):
        with self.assertRaises(ValueError):
            self.search.for_test(self.search.bank)
        with self.assertRaises(ValueError):
            self.test_ev.evaluate([.4, .5, .3])
        with self.assertRaises(ValueError):
            self.search.assess([.2, .4, .4, .1])

    def test_violation_and_zero_public_share(self):
        # Mot luong khong duoc cap cong suat lam Bob truot buoc SIC tuong ung.
        r = self.search.evaluate_allocation([.2, 0., .8, .1])
        v = r.metrics["violation_parts"]
        self.assertEqual(v["sic"], 1)
        self.assertEqual(v["bob_outage"], 9.)
        self.assertGreaterEqual(v["public_qos"], 1.)
        self.assertFalse(r.feasible)
        self.assertEqual(sum(v.values()), r.violation)

    def test_empirical_ties_and_distinct_values(self):
        for a, b in (([1., 1., 2., 3.], [1., 2., 2., 4.]),
                     ([1.2356, 2.1374, 2.9356, 4.1278], [1.6542, 2.1381, 3.4672, 4.8953])):
            x, y = np.array(a), np.array(b)
            emp = empirical_min(x, y)
            # Duyet truc tiep cac nguong de doi chieu khi co mau trung nhau.
            brute = min(np.mean(x > t) + np.mean(y <= t) for t in np.r_[0., x, y])
            self.assertEqual(emp["dep_min"], brute)
