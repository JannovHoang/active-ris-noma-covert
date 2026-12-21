"""Các đối chứng số cho mô hình vật lý. Dùng bố trí riêng, không huấn luyện."""
import numpy as np
import torch

from ..allocations import decode, encode
from ..models import AllocationNetwork
from ..radio import RadioState
from .evaluator import Evaluator, empirical_min, decisions
from .learning import graph_for, normalizer, predict
from .radio import allocation_domain, powers, physical_checks, with_power, calibrated
from .scenario import P, PROFILE, cases, layout_for, screen, search_context
from .search import choose_label, by_k


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def check_detector():
    for a, b in (([1, 1, 2, 2], [1, 2, 2, 5]), ([0, 1], [0, 1]), ([2, 2], [3, 4])):
        x, y = np.array(a), np.array(b)
        emp = empirical_min(x, y)
        brute = min(np.mean(x > t) + np.mean(y <= t) for t in np.r_[0, x, y])
        np.testing.assert_allclose(emp["dep_min"], brute, rtol=0, atol=1e-15)
    for xi, dep, ok in ((.90, .90, True), (.90, .89999, False)):
        outcome = decisions({"alice": True}, True, [.2], [.2], .1, .1, dep, xi)
        require(all(outcome.values()) == ok, "DEP boundary")
    require(not all(decisions({}, True, [.19], [.2], .1, .1, .92, .9).values()), "QoS")
    require(not all(decisions({}, True, [.21], [.2], .10001, .1, .92, .9).values()), "Outage")
    require(not all(decisions({}, False, [.21], [.2], .1, .1, .92, .9).values()), "SIC")


def check_labels():
    sample = dict(profile=PROFILE, layout_id=930000, k=1, case_index=0, power_dbm=35., xi=.90,
                  order=[0], allocation=[.2, .8, .15])
    candidate = dict(sample, seed=101, budget=1800, search_entropy=(1,))
    for search_ok, selection_ok in ((True, True), (False, True), (True, False), (False, False)):
        row = dict(sample, role="selection", passed=selection_ok, failed=[] if selection_ok else ["dep"],
                   entropy=(2,))
        label, reason = choose_label(dict(candidate, search_feasible=search_ok), row)
        require((label is not None) == (search_ok and selection_ok) == (reason is None), "Label rule")
    rows = [dict(k=k, method="full", passed=ok, bob_rate=rate)
            for k, ok, rate in [(2,True,4.), (2,True,2.), (3,True,2.), (3,False,5.), (4,False,3.)]]
    summary = by_k(rows)
    require([r["mean_bob_rate_pass"] for r in summary] == [3., 2., None], "Conditional means")
    require([r["pass_fraction"] for r in summary] == [1., .5, 0.], "Missing and failed cases")


def check_bounds(rt):
    c, layout = layout_for(rt, 930000, 2)
    require((c["n_ris"], c["kappa"], c["rician_k"], c["moment_ddof"]) == (32, .1, 1., 0),
            "RIS, distortion, Rician and covariance parameters")
    for power, target in [(30, .587084), (35, .317565), (40, .100133)]:
        cfg = with_power(c, layout, power)
        state = RadioState.from_config(cfg, layout)
        limits = allocation_domain(cfg, layout)
        np.testing.assert_allclose(limits.s.upper, target, atol=5e-7, rtol=0)
        require(limits.s.lower == 1e-12 and limits.diagnostics["s_L"] == 0, "Strict s lower")
        require(limits.mb.upper == .5-1e-12, "Bob share upper")
        y = np.array([.2, .3, .5, limits.s.upper])
        p = powers(state, y[-1])
        require(all(physical_checks(p, y, limits).values()), "Upper end should be valid")
        np.testing.assert_allclose(p["pa_nominal_w"]+p["pr_nominal_w"], state.p0_w)
        require(not physical_checks(p, np.array([.5, .2, .3, y[-1]]), limits)["mb"], "mb=0.5")
        require(not physical_checks(p, np.array([.2, .3, .5, 0.]), limits)["s"], "s=0")
        bad = powers(state, y[-1] + 1e-6)
        require(bad["pr_nominal_w"] > 1 or bad["rho2"] > 1000, "s above upper end")
        print(f"  {power} dBm: P0={state.p0_w:.6f} W, s_U={limits.s.upper:.6f}", flush=True)


def check_case(rt, context, k):
    c, layout, bank, order = context
    case = dict(case_index=0, power_dbm=35., xi=.9)
    e = Evaluator(rt, *context, case)
    bounds = e.domain.array()
    np.testing.assert_allclose(bounds[0,0], .01*(2**.1-1) + 1e-12, rtol=0., atol=1e-15)
    cap = .5-1e-12 if k < 5 else 1.01 * 2**(-.2*k) - .01
    np.testing.assert_allclose(bounds[0,1], cap, atol=1e-15, rtol=0.)
    for z in (np.linspace(.32, .72, k+1), np.zeros(k+1), np.ones(k+1)):
        y = decode(z, order, e.domain)
        p = powers(e.state, y[-1])
        require(all(physical_checks(p, y, e.domain).values()), "Decoded allocation")
        np.testing.assert_allclose(decode(encode(y, order, e.domain), order, e.domain), y,
                                   atol=2e-14, rtol=0)
        if k == 1:
            require(y[0] < y[1] and y[1] == 1-y[0], "One Carol")
        search = e.evaluate(z)
        require(search.metrics["dep_target"] == .91 and search.metrics["qos_target"] == [.2]*k,
                "Search margins applied once")
        rb, rates, outage, sic = e._direct_metrics(y, p)
        np.testing.assert_allclose([rb, *rates, outage],
                                   [search.score, *search.metrics["public_rates_sic"], search.metrics["bob_outage"]],
                                   rtol=2e-12, atol=1e-13)
        require(sic == search.metrics["sic"], "Direct and reduced SIC disagree")
        if z[0] != .32:
            continue
        opt, moments = e._gamma(p, y[0])
        v0, v1 = e.observations(y)
        for name, values in (("h0", v0), ("h1", v1)):
            stats = moments[name]
            np.testing.assert_allclose([stats["mean_w"], stats["variance_w2"]],
                                       [(values-e.w_noise).mean(), values.var(ddof=0)], rtol=1e-11, atol=0.)
        require("brentq" in opt["solver"] and opt["dep_min"] <= 1., "Gamma minimum")
        reference = rt.module("dep").minimize_empirical_dep(v0, v1)
        np.testing.assert_allclose(empirical_min(v0, v1)["dep_min"], reference["dep"], atol=1e-15)
        for delta in P["deltas"]:
            corrected = calibrated(y, delta, bounds)
            require(corrected[-1] == y[-1] and corrected[0] <= y[0], "Calibration")
            np.testing.assert_allclose(corrected[1:-1]/(1-corrected[0]), y[1:-1]/(1-y[0]))
    return graph_for(e, "train" if 2 <= k <= 5 else "test")


def run_checks(rt):
    torch.set_num_threads(1)
    check_bounds(rt)
    check_detector()
    check_labels()
    require(P["samples"] == dict(screen=10000, search=10000, selection=100000,
                                 audit=100000, model=100000, budget=100000, test=100000),
            "Fading sample counts")
    require(P["open_endpoint_shift"] == 1e-12 and P["qos_search_margin"] == 0
            and P["dep_search_margin"] == .01 and P["qos_public"] == .2
            and P["outage_bob_max"] == P["target_public"] == P["target_bob"] == .1,
            "Search and audit targets")
    require(P["deltas"] == [0, .005, .01] and P["short_budgets"] == [150, 300, 450]
            and P["pso"]["swarm_size"] == 30 and P["pso"]["sweeps"] == 60,
            "PSO budget")
    require(P["root_seed"] == 7 and P["parameter_seed"] == 9173, "Layout seeds")
    require(P["label_seed"] == 101 and P["train_seeds"] == [7, 17, 27]
            and P["evaluation_seeds"] == [101, 202, 303], "Seed protocol")
    require((P["alice_m"], P["ris_m"], P["normal"], P["axis"]) ==
            ([0,0], [95,5], [0,-1], [1,0]), "RIS location or orientation")
    require(P["carrier_hz"] == 3.5e9 and P["spacing_wavelengths"] == .5, "Array spacing")
    lid = 930000
    pairs = cases(lid)
    for key, low, high in (("xi", .75, .95), ("power_dbm", 30., 40.)):
        bins = sorted(int((r[key] - low)*8/(high-low)) for r in pairs)
        require(bins == list(range(8)), "Latin hypercube")
    record = screen(rt, lid, range(1,7))
    require(record["accepted"], "Unexpected rank on the fixed diagnostic layout")
    ref = np.array(record["by_k"][-1]["receiver_xy"])
    graphs = []
    require(P["bob_xy"] == [[105, 115], [-5, 5]] and P["willie_xy"] == [[96, 104], [-4, 4]]
            and P["public_xy"] == [[102, 122], [-8, 5]], "Receiver domains")
    for k in range(1, 7):
        context = search_context(rt, record, k)
        c, layout, bank, order = context
        np.testing.assert_array_equal(layout.receiver_xy, np.vstack([ref[:k+1], ref[-1]]))
        require(np.all(layout.receiver_xy[:, 1] < 5.) and np.all(layout.distance_ru_m >= .1),
                "Receiver geometry")
        require(bank.aligned and len(bank.h_tilde) == 10000, "Channel samples")
        require(bank.key != record["by_k"][k-1]["entropy"], "Independent screening")
        graphs.append(check_case(rt, context, k))
    print("  K=1..6: ULA, SIC, power, DEP, margins and label decisions OK", flush=True)
    norm = normalizer(rt, graphs[1:5])
    for kind, count in (("gnn", 24387), ("mlp", 24291)):
        torch.manual_seed(7)
        net = AllocationNetwork(rt, kind)
        require(sum(p.numel() for p in net.parameters()) == count, f"{kind}: architecture changed")
        for g, y in zip(graphs, predict(rt, net, graphs, norm), strict=True):
            calibrated(y, 0., g["physical_bounds"])
        print(f"  {kind.upper()}: {count} parameters, forward pass OK", flush=True)
