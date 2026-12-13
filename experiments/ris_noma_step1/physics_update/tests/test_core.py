import unittest
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from physics_update.allocations import decode, encode, physical_vector
from physics_update.moments import PairedMoments
from physics_update.radio import Domain, Interval, RadioState, allocation_domain, read_profile, rf_report


def example(k=6, power=40.):
    c = {"n_public": k, "n_ris": 32, "kappa": .1, "total_dbm": power,
         "circuit_w": {"switch": .0001, "dc": .00031622776601683794},
         "noise_dbm": {"ris": -70.}, "bounds": {"mb": [.05, .49], "s": [.05, .95]},
         "requirements": {"qos_public": [.20] * k}}
    return c, SimpleNamespace(loss_ar=22500.)


class CoreChecks(unittest.TestCase):
    def test_covariance_matches_direct_variance(self):
        rng = np.random.default_rng(1301)
        x = rng.gamma(2., 3., 4096)
        for y in (.7 * x + rng.exponential(1., len(x)), 20. / (1 + x)):
            for ddof in (0, 1):
                m = PairedMoments.from_xy(x, y, ddof)
                mu, variance = m.combine(.12, .7, 11.)
                direct = 11. * (.12 * x + .7 * y)
                np.testing.assert_allclose([mu, variance], [direct.mean(), direct.var(ddof=ddof)], rtol=2e-14)
                omitted = 11. ** 2 * (.12 ** 2 * x.var(ddof=ddof) + .7 ** 2 * y.var(ddof=ddof))
                self.assertGreater(abs(variance - omitted), 1.)

    def test_zero_covariance_and_degenerate_moments(self):
        x, y = np.array([1., 1., 3., 3.]), np.array([2., 4., 2., 4.])
        m = PairedMoments.from_xy(x, y)
        self.assertEqual(m.covariance[0, 1], 0.)
        self.assertAlmostEqual(m.combine(2., 3., 5.)[1], 25. * (4 * x.var() + 9 * y.var()))
        with self.assertRaises(ValueError):
            PairedMoments.from_xy(np.ones(4), np.ones(4)).combine(1., 1., 1.)

    def test_qos_bound_and_retained_design_cap(self):
        p = read_profile()
        for k in range(2, 6):
            c, layout = example(k)
            self.assertEqual(allocation_domain(c, layout, p).mb.upper, .49)
        c, layout = example(6)
        domain = allocation_domain(c, layout, p)
        self.assertAlmostEqual(domain.mb.upper, .4296280344645426, places=14)
        # Tren can nay, tong tran public da nho hon tong QoS: chac chan bat kha thi.
        self.assertLess(np.log2(1.01 / (domain.mb.upper + 1e-8 + .01)), 1.2)

    def test_rf_interval_against_direct_grid(self):
        p = read_profile()
        for power in (30., 33., 37., 40.):
            for loss in (100., 22500., 1e6):
                c, layout = example(power=power)
                layout.loss_ar = loss
                d, state = allocation_domain(c, layout, p), RadioState.from_config(c, layout)
                if d.s.status != "empty":
                    self.assertTrue(all(rf_report(state, d.s.lower, p)[1].values()))
                    self.assertTrue(all(rf_report(state, d.s.upper, p)[1].values()))
                for s in np.linspace(.05, .95, 801):
                    direct = all(rf_report(state, s, p)[1].values())
                    by_interval = d.s.lower <= s <= d.s.upper
                    self.assertEqual(direct, by_interval)
                if d.s.status != "empty" and d.s.upper < .95:
                    self.assertFalse(all(rf_report(state, min(.95, d.s.upper + 1e-7), p)[1].values()))

    def test_alice_nonbinding_control_and_empty_domain(self):
        p = read_profile()
        off = dict(p, alice_mean_rf_max_w=None)
        for power in np.linspace(30., 40., 11):
            c, layout = example(power=float(power))
            a, b = allocation_domain(c, layout, p), allocation_domain(c, layout, off)
            np.testing.assert_array_equal(a.array(), b.array())
            self.assertLess(RadioState.from_config(c, layout).powers(.05)["alice_mean_rf_w"], 10.)
        c, layout = example()
        empty = allocation_domain(c, layout, dict(p, alice_mean_rf_max_w=.001))
        self.assertEqual(empty.s.status, "empty")
        with self.assertRaises(ValueError):
            empty.array()

    def test_nominal_budget_and_gain_squared(self):
        c, layout = example()
        r = RadioState.from_config(c, layout)
        self.assertAlmostEqual(r.p0_w, 10 - 32 * sum(c["circuit_w"].values()))
        v = r.powers(.1)
        self.assertAlmostEqual(v["pa_nominal_w"] + v["pr_nominal_w"], r.p0_w)
        self.assertAlmostEqual(v["rho"] ** 2, v["rho2"])
        self.assertAlmostEqual(v["ris_mean_rf_w"], v["rho2"] * 32 * (1.01 * v["pa_nominal_w"] / layout.loss_ar + 1e-10))

    def test_decoder_user_id_roundtrips(self):
        rng, p = np.random.default_rng(192), read_profile()
        for k in range(1, 9):
            c, layout = example(k)
            domain = allocation_domain(c, layout, p)
            for _ in range(20):
                order = rng.permutation(k)
                z = rng.random(k + 1)
                allocation = decode(z, order, domain)
                np.testing.assert_allclose(decode(encode(allocation, order, domain), order, domain), allocation, atol=2e-15, rtol=0)
                self.assertAlmostEqual(sum(allocation[:-1]), 1., places=14)

    def test_singleton_and_invalid_inputs(self):
        d = Domain(Interval(.2, .2), Interval(.1, .1), {})
        a = decode([.7, .6, .9], [1, 0], d)
        np.testing.assert_allclose(a, [.2, .32, .48, .1], atol=1e-15)
        np.testing.assert_allclose(decode(encode(a, [1, 0], d), [1, 0], d), a)
        for bad in ([.2, .4, .3, .1], [.2, -.1, .9, .1]):
            with self.assertRaises(ValueError):
                physical_vector(bad, 2)
        with self.assertRaises(ValueError):
            decode([.1, .2, 1.1], [0, 1], d)
        c, layout = example()
        c["kappa"] = 2.
        with self.assertRaises(ValueError):
            allocation_domain(c, layout, read_profile())


if __name__ == "__main__":
    unittest.main()

