"""Regenerate two fixed audit groups to check saved physics, without new PSO."""
from copy import deepcopy
from .design import jobs
from .engine import load_group
from .physics import assess, context
from .storage import identity, save


def close_values(actual, expected, path="assessment"):
    import numpy as np
    if isinstance(actual, dict):
        if set(actual) != set(expected):
            raise ValueError(f"Replay keys differ: {path}")
        for key in actual:
            close_values(actual[key], expected[key], path + "." + key)
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"Replay lengths differ: {path}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            close_values(a, b, f"{path}[{i}]")
    elif type(actual) in (int, float) and type(expected) in (int, float):
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14, err_msg=path)
    elif actual != expected:
        raise ValueError(f"Replay discrete value differs: {path}")


def replay(runtime, manifest, output):
    signature, plan = manifest["manifest_sha256"], manifest["plan"]
    group_jobs = jobs(plan)
    # Chon truoc hai vi tri: train/K nho nhat va validation/K lon nhat.
    fixed = [group_jobs[0], group_jobs[-1]]
    assessed = 0
    for job in fixed:
        saved = load_group(output, "audit", job, signature)
        search = load_group(output, "search", job, signature)
        by_id = {r["scenario_id"]: r for r in search["cases"]}
        c, layout, bank, _ = context(runtime, job, plan, "audit")
        for row in saved["rows"]:
            case = by_id[row["scenario_id"]]
            cc = deepcopy(c)
            cc["total_dbm"] = case["power_dbm"]
            actual = assess(runtime, cc, layout, bank, search["order"], row["allocation_original_id"], case["xi"], manifest, "audit")
            close_values(actual, {k: v for k, v in row.items() if k not in ("scenario_id", "selected_id")})
            assessed += 1
        del bank
    value = {"manifest_sha256": signature, "completed": True, "group_ids": [j["id"] for j in fixed],
             "audit_bank_generations": len(fixed), "selected_labels_recomputed": assessed,
             "new_pso_runs": 0, "new_training_runs": 0, "final_test_used": False,
             "scope": "Replay of two predeclared saved audit groups, not an additional independent acceptance test."}
    save(output / "replay.json", value)
    return value
