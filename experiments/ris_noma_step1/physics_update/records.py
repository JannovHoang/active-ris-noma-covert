"""Version guards for future label generation and checkpoint persistence."""
from .allocations import physical_vector, domain_checks, valid_order
from .radio import allocation_domain
from .graph import profile_signature, scenario_signature


def label_record(c, layout, profile, allocation, *, scenario_id, order, xi, audit, bank_roles):
    # Chi dong goi mot nghiem da qua selection; ham nay khong chay PSO hay tao nhan.
    a = physical_vector(allocation, c["n_public"])
    order = valid_order(order, c["n_public"])
    if (audit.get("schema") != "physics_update_v1" or audit.get("physics_profile_sha256") != profile_signature(profile)
            or audit.get("allocation_original_id") != a.tolist() or audit.get("order") != order.tolist()
            or audit.get("scenario_sha256") != scenario_signature(c, layout, order, xi, profile)):
        raise ValueError("Audit identity does not match the updated allocation/profile/order")
    if not audit.get("passed") or not all(domain_checks(a, allocation_domain(c, layout, profile)).values()):
        raise ValueError("An updated label must pass the updated physical audit")
    if set(bank_roles) != {"search", "selection"} or bank_roles["search"] == bank_roles["selection"]:
        raise ValueError("Label selection needs distinct declared search and selection banks")
    return {"schema": "physics_update_v1", "scenario_id": scenario_id, "n_public": c["n_public"],
            "allocation_original_id": a.tolist(), "order": order.tolist(), "xi": float(xi),
            "physics_profile_sha256": profile_signature(profile), "bank_roles": bank_roles,
            "audit": audit, "final_test_used": False}

