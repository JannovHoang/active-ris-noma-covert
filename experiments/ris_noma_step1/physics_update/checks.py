"""Step-one checks: fixed proposals, no optimization, labels, or training."""
from copy import deepcopy
import gc
import io
from pathlib import Path
import unittest
import numpy as np
from .allocations import decode, encode
from .evaluator import AllocationEvaluator, assess_allocation
from .graph import fit_normalizer, pack_graphs, profile_signature, statistical_graph
from .moments import PairedMoments
from .radio import RadioState, allocation_domain, rf_report
from .runtime import HERE, digest, read_json


def close(actual, expected, *, atol=5e-10, rtol=1e-10):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def inventory(repo):
    paths = [repo / "results" / "step7h_development32", repo / "experiments" / "ris_noma_step1"]
    paths += [repo / "tools" / name for name in ("covariance_audit", "power_bounds", "hybrid_bounds", "rf_limits")]
    result = {}
    for root in paths:
        for p in root.rglob("*") if root.exists() else []:
            if p.is_file() and "physics_update" not in p.relative_to(repo).parts and "__pycache__" not in p.parts:
                result[str(p.relative_to(repo))] = digest(p)
    return result


def core_checks():
    from .tests.test_core import CoreChecks
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CoreChecks))
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return {"tests_run": result.testsRun, "successful": True, "log": stream.getvalue()}


def neural_checks(runtime, graphs, configs, layouts, profile):
    import torch
    from .models import AllocationNetwork, DynamicPowerHead, allocation_loss, checkpoint_metadata, import_archived_weights, tensor_batch
    torch.manual_seed(14001)
    torch.set_num_threads(1)
    # Chi fit normalizer gia lap de test giao dien; khong luu hay thay normalizer cu.
    normalizer = fit_normalizer(runtime, graphs, split="train")
    try:
        fit_normalizer(runtime, graphs, split="validation")
        raise AssertionError("Validation normalizer fitting was accepted")
    except ValueError:
        pass
    packed = tensor_batch(pack_graphs(runtime, graphs, normalizer))
    original = runtime.module("multik_graph")
    indices = read_json(runtime.development / "models.json")
    reports = {}
    for kind, expected_count in (("gnn", 24387), ("mlp", 24291)):
        model = AllocationNetwork(runtime, kind)
        count = sum(p.numel() for p in model.parameters())
        if count != expected_count:
            raise AssertionError(f"Unexpected {kind} parameter count: {count}")
        saved = import_archived_weights(model, runtime.development / indices[f"{kind}_s7"]["path"])
        model.eval()
        # Doi chieu weight cu o chinh feature va bounds cu; chi forward, khong train.
        old, _ = runtime.module("curve_models").load_model(runtime.development / indices[f"{kind}_s7"]["path"])
        legacy_graphs = [deepcopy(g) for g in graphs]
        for graph in legacy_graphs:
            graph["global_raw"][11:15] = [.05, .49, .05, .95]
        data = tensor_batch(original.pack_graphs(legacy_graphs, saved["normalization"]))
        with torch.inference_mode():
            a = old(**data).double()
            b = model(**data, physical_bounds=torch.tensor([[[.05, .49], [.05, .95]]] * len(graphs), dtype=torch.float64))
            error = float((a - b).abs().max())
            close(b.numpy(), a.numpy(), atol=2e-7)
            predicted = model(**packed)
        if predicted.dtype != torch.float64:
            raise AssertionError("Physical head must return float64 allocations")
        for i, (graph, c, layout) in enumerate(zip(graphs, configs, layouts)):
            one = tensor_batch(pack_graphs(runtime, [graph], normalizer))
            with torch.inference_mode():
                single = model(**one)[0].numpy()
            k = graph["n_public"]
            y = np.r_[predicted[i, :k + 1].numpy(), predicted[i, -1].item()]
            close(single, y, atol=3e-7)
            close(y[:-1].sum(), 1., atol=2e-15)
            if not all(rf_report(RadioState.from_config(c, layout), y[-1], profile)[1].values()):
                raise AssertionError("New neural head emitted an RF-invalid allocation")
        # Hoan vi public node, endpoint va feature cung nhau; Bob van o node 0.
        g = deepcopy(graphs[-1])
        k = g["n_public"]
        permutation = np.r_[0, np.arange(k, 0, -1)]
        inverse = np.argsort(permutation)
        g["node_raw"] = np.asarray(g["node_raw"])[permutation].tolist()
        g["edge_index"] = inverse[np.asarray(g["edge_index"])].tolist()
        with torch.inference_mode():
            permuted = model(**tensor_batch(pack_graphs(runtime, [g], normalizer)))[0].numpy()
        expected = np.r_[predicted[-1, 0].item(), predicted[-1, 1:k + 1].numpy()[::-1], predicted[-1, -1].item()]
        close(permuted, expected, atol=3e-7)
        # Chi backward de kiem tra gradient; khong khoi tao optimizer va khong update weight.
        weights_before = {name: p.detach().clone() for name, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        prediction = model(**packed)
        target = prediction.detach().clone()
        target[:, 0] += .01
        target[:, -1] -= .01
        loss = allocation_loss(prediction, target, packed["node_mask"])
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients) or not any(bool((g != 0).any()) for g in gradients):
            raise AssertionError("Missing or nonfinite neural gradients")
        for name, p in model.named_parameters():
            if not torch.equal(p.detach(), weights_before[name]):
                raise AssertionError("A diagnostic backward changed model weights")
        meta = checkpoint_metadata(model, profile_signature(profile), normalizer, label_schema="physics_update_v1")
        if meta["physical_gradient"]:
            raise AssertionError("Supervised interface was marked as physics-gradient training")
        reports[kind] = {"parameters": count, "message_or_pointwise_layers": 2,
                         "legacy_weight_forward_max_abs_error": error, "padding_invariant": True,
                         "public_permutation_equivariant": True, "gradient_finite_nonzero": True,
                         "weights_unchanged_after_backward": True, "optimizer_steps": 0}
    # Cac logit cuc doan phai van o trong cap RF, ke ca sigmoid bang 0 hoac 1 do underflow.
    bounds = packed["physical_bounds"]
    head = DynamicPowerHead()
    for sign in (-1., 1.):
        logits = torch.full((len(graphs),), sign * 1000.)
        with torch.inference_mode():
            a = head(logits, torch.zeros(packed["node_mask"][:, 1:].shape), logits, packed["node_mask"][:, 1:], bounds)
        for i, (c, layout) in enumerate(zip(configs, layouts)):
            if not all(rf_report(RadioState.from_config(c, layout), a[i, -1].item(), profile)[1].values()):
                raise AssertionError("Extreme-logit RF boundary failure")
        if not torch.equal(a[:, 1:-1][~packed["node_mask"][:, 1:]], torch.zeros_like(a[:, 1:-1][~packed["node_mask"][:, 1:]])):
            raise AssertionError("Padding received public power")
    return {"models": reports, "extreme_logit_rf_boundaries": True,
            "normalizer_check_is_diagnostic_only": True, "validation_fit_rejected": True,
            "optimizer_steps": 0, "torch_version": torch.__version__}


def integration_checks(runtime, profile, notify=print):
    reference = read_json(HERE / "regression.json")
    rows, graphs, configs, layouts = [], [], [], []
    max_errors = {"dep_gamma": 0., "dep_empirical": 0., "bob_rate": 0., "covariance_variance_relative": 0.}
    point_diagnostics = 0
    for group in reference["groups"]:
        notify(f"Checking fixed development allocations: {group['job']['id']} ({group['samples']} fading samples)")
        c, layout, bank, _ = runtime.context(group["job"], group["samples"], group["entropy"])
        c["total_dbm"] = group["power_dbm"]
        paired = PairedMoments.from_bank(bank, c.get("moment_ddof", 1))
        state = RadioState.from_config(c, layout)
        audits_by_id = {}
        for saved in group["rows"]:
            constants = saved["constants"]
            audit = assess_allocation(runtime, c, layout, bank, saved["order"], saved["allocation"], saved["xi"],
                                      profile, constants["pool_size"], constants["alpha_family"])
            audits_by_id[saved["id"]] = audit
            for field, old in (("dep_gamma", "dep_gamma_with_covariance"), ("dep_empirical", "dep_empirical"), ("bob_rate", "bob_rate")):
                error = abs(audit[field] - saved[old])
                max_errors[field] = max(max_errors[field], error)
                close(audit[field], saved[old])
            for field in ("dep_lower", "public_mean_rate_sic", "public_rate_lower_sic", "bob_outage", "bob_outage_upper",
                          "pa_nominal_w", "pr_nominal_w", "rho2", "alice_mean_rf_w", "ris_mean_rf_w"):
                close(audit[field], saved[field])
            for field in ("passed_communication", "passed_rf", "passed", "rf_checks", "point_checks_without_dep", "bound_checks_without_dep"):
                if audit[field] != saved[field]:
                    raise AssertionError(f"Saved regression mismatch: {saved['id']} {field}")
            # Doi chieu objective co cache voi bo cham tinh lai tu tung decoder.
            objective = AllocationEvaluator(runtime, c, layout, bank, saved["order"], profile)
            fast = objective.evaluate_allocation(saved["allocation"], saved["xi"])
            point_diagnostics += 1
            close(fast.score, audit["bob_rate"], atol=1e-12)
            close(fast.metrics["public_mean_rate_bit_s_hz"], audit["public_mean_rate_sic"], atol=1e-12)
            close(fast.metrics["bob_outage_estimate"], audit["bob_outage"], atol=1e-14)
            close(fast.metrics["dep_min"], audit["dep_gamma"], atol=1e-12)
            if fast.feasible != (fast.violation == 0):
                raise AssertionError("Feasibility-first Outcome invariant failed")
            rows.append({"id": saved["id"], "passed": audit["passed"], "passed_communication": audit["passed_communication"],
                         "passed_rf": audit["passed_rf"], "dep_gamma": audit["dep_gamma"], "dep_empirical": audit["dep_empirical"],
                         "bob_rate": audit["bob_rate"], "rf_checks": audit["rf_checks"]})
        chosen = next(s for s in group["rows"] if s["passed"])
        # Kiem tra dinh danh audit de khong gan nham ket qua cham cho nhan khac.
        from .records import label_record
        valid_audit = audits_by_id[chosen["id"]]
        label_record(c, layout, profile, chosen["allocation"], scenario_id="diagnostic_only", order=chosen["order"], xi=chosen["xi"],
                     audit=valid_audit, bank_roles={"search": "diagnostic_search", "selection": "diagnostic_selection"})
        wrong_audit = dict(valid_audit, physics_profile_sha256="legacy")
        try:
            label_record(c, layout, profile, chosen["allocation"], scenario_id="diagnostic_only", order=chosen["order"], xi=chosen["xi"],
                         audit=wrong_audit, bank_roles={"search": "diagnostic_search", "selection": "diagnostic_selection"})
            raise AssertionError("Mismatched label/audit profile accepted")
        except ValueError:
            pass
        objective = AllocationEvaluator(runtime, c, layout, bank, chosen["order"], profile, search=True)
        position = encode(chosen["allocation"], chosen["order"], objective.domain)
        outcome = objective.evaluate(position, chosen["xi"])
        point_diagnostics += 1
        close(outcome.metrics["dep_target_used"], chosen["xi"] + .03, atol=1e-15)
        close(outcome.metrics["qos_target_sic"], np.asarray(c["requirements"]["qos_public"])[chosen["order"]] + .01, atol=1e-15)
        close(decode(position, chosen["order"], objective.domain), chosen["allocation"], atol=1e-14)
        # Var truc tiep tren cap Z phai khop quadratic covariance, ke ca rho^4.
        powers = state.powers(chosen["allocation"][-1])
        a1 = (1 + c["kappa"] ** 2) * powers["pa_nominal_w"] / (layout.loss_ar * layout.loss_ru[-1])
        b = state.noise_r_w / layout.loss_ru[-1]
        x, y = np.abs(bank.h_tilde[:, -1]) ** 2, np.abs(bank.g_scalar_tilde[:, -1]) ** 2
        for a in ((1 - chosen["allocation"][0]) * a1, a1):
            mu, variance = paired.combine(a, b, powers["rho2"])
            direct = powers["rho2"] * (a * x + b * y)
            close(mu, direct.mean(), atol=0., rtol=5e-13)
            close(variance, direct.var(ddof=paired.ddof), atol=0., rtol=5e-13)
            max_errors["covariance_variance_relative"] = max(max_errors["covariance_variance_relative"], abs(variance / direct.var(ddof=paired.ddof) - 1))
        graphs.append(statistical_graph(runtime, c, layout, bank, chosen["order"], chosen["xi"], profile))
        configs.append(deepcopy(c))
        layouts.append(layout)
        del bank, objective, direct, x, y
        gc.collect()
    if not any(r["passed"] for r in rows) or not any(not r["passed"] for r in rows):
        raise AssertionError("Regression needs both accepted and rejected proposals")
    notify("Checking GNN/MLP forward, masks, permutation and gradients (zero optimizer steps)")
    neural = neural_checks(runtime, graphs, configs, layouts, profile)
    return {"saved_development_rows": len(rows), "independent_audits": len(rows), "audit_identity_guards_checked": True,
            "diagnostic_objective_calls": point_diagnostics, "audit_flags_match_saved_rf_results": True,
            "search_margins_applied_once": True, "direct_covariance_variance_matches": True,
            "max_errors": max_errors, "rows": rows, "neural": neural}

