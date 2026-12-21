"""Hình học hai chiều, kênh Rician và các luồng số ngẫu nhiên độc lập."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from ..runtime import Runtime, read_json, digest
from ..graph import profile_signature

HERE = Path(__file__).resolve().parent
P = read_json(HERE / "config.json")
PROFILE = profile_signature(P)


def open_runtime(repo):
    """Kiểm tra mã dùng lại trước khi nạp. Chỉ đọc dữ liệu nền đã lưu."""
    root = HERE.parent
    if root != Path(repo).resolve() / "experiments" / "ris_noma_step1" / "physics_update":
        raise ValueError("Wrong repository root or package location")
    ids = read_json(root.parent / "physics_pilot" / "core_manifest.json")["files"]
    inherited = {r["path"]: r["sha256_text_lf"] for r in ids}
    for name in ("__init__.py", "allocations.py", "baseline.json", "graph.py",
                 "models.py", "moments.py", "radio.py", "runtime.py"):
        if digest(root / name, text=True) != inherited[name]:
            raise ValueError(f"Check the original physics_update/{name} before using v2")
    rt = Runtime(repo)
    # Ba tệp này được import gián tiếp khi dựng các lớp PyTorch của mô hình gốc.
    snapshot = rt.development / "source_snapshot" / "step7h" / "frozen_runtime"
    for f, expected in IMPORT_FILES.items():
        if digest(snapshot / f, text=True) != expected:
            raise ValueError(f"Unexpected archive dependency {f}")
    if str(snapshot) not in sys.path:
        sys.path.insert(0, str(snapshot))
    if P["schema"] != "active_ris_noma_v2" or len(set(P["streams"].values())) != len(P["streams"]):
        raise ValueError("Invalid protocol or repeated random streams")
    return rt


def cases(layout_id):
    """Một mẫu Latin Hypercube duy nhất cho mọi K của cùng mã bố trí."""
    key = [P["root_seed"], layout_id, P["streams"]["parameters"], P["parameter_seed"]]
    rng = np.random.default_rng(key)
    n = P["cases_per_layout"]
    a, b = P["power_dbm_range"]
    l, u = P["dep_range"]
    powers = a + (np.arange(n) + rng.random(n)) / n * (b - a)
    xi = l + (rng.permutation(n) + rng.random(n)) / n * (u - l)
    return [dict(case_index=i, power_dbm=float(powers[i]), xi=float(xi[i])) for i in range(n)]


def layout_for(rt, layout_id, k):
    """Giữ cùng Bob, Willie và K người dùng đầu khi tăng số luồng."""
    if type(k) is not int or k not in range(1, 7) or type(layout_id) is not int or layout_id < 0:
        raise ValueError("Expected K in 1..6 and a nonnegative layout ID")
    source = read_json(rt.development / "inputs" / "physics.json")["base_config"]
    c = {key: deepcopy(source[key]) for key in
         ("n_ris", "rician_k", "kappa", "pathloss", "circuit_w", "min_link_distance_m")}
    c.update(profile=P["schema"], layout_id=layout_id, n_public=k, root_seed=P["root_seed"],
             moment_ddof=0, noise_dbm=dict(ris=-70., bob=-70., public=[-70.] * k, willie=-70.),
             requirements=dict(qos_public=[P["qos_public"]] * k, target_bob=P["target_bob"],
                               target_public=[P["target_public"]] * k,
                               outage_bob_max=P["outage_bob_max"]))
    # Cùng khóa tọa độ cho mọi K. Hai nửa độ rộng công khai là 10 m và 6,5 m.
    rng = np.random.default_rng([c["root_seed"], layout_id, 14])
    area = np.array(P["public_xy"], dtype=float)
    c["positions"] = dict(alice=P["alice_m"], ris=P["ris_m"], public_center=area.mean(axis=1).tolist())
    for node in ("bob", "willie"):
        rectangle = np.array(P[node + "_xy"], dtype=float)
        c["positions"][node] = rng.uniform(*rectangle.T).tolist()
    c["public_half_width_m"] = np.ptp(area, axis=1) / 2.
    layout = rt.module("geometry").sample_layout(c, np.random.default_rng([c["root_seed"], layout_id, 0]))
    c["public_half_width_m"] = c["public_half_width_m"].tolist()
    endpoints = np.vstack([P["alice_m"], layout.receiver_xy])
    if not np.all((endpoints - P["ris_m"]) @ np.array(P["normal"]) > 0):
        raise ValueError("Node on or behind the RIS plane")
    los = rt.module("geometry_los")
    settings = dict(array_axis=P["axis"], carrier_hz=P["carrier_hz"],
                    spacing_wavelengths=P["spacing_wavelengths"])
    elements = los.array_elements(P["ris_m"], c["n_ris"], P["carrier_hz"],
                                  P["spacing_wavelengths"], P["axis"])
    phases = los.relative_los_phases(endpoints, P["ris_m"], elements, los.SPEED_OF_LIGHT / P["carrier_hz"])
    c["los"] = dict(mode="explicit_phases", ar_phase_rad=phases[0].tolist(), ru_phase_rad=phases[1:].tolist())
    c["array"] = settings
    return c, layout


@dataclass(frozen=True)
class Bank:
    """Các đại lượng đủ để chấm. Không giữ tensor kênh ba chiều sau khi cộng pha."""
    h_tilde: np.ndarray
    g_scalar_tilde: np.ndarray
    signal_gain_tilde: np.ndarray
    noise_gain_tilde: np.ndarray
    mean_h_ar_power: float
    role: str
    key: tuple
    aligned: bool


def fading(rt, c, layout, role):
    # Chia khối 10.000 mẫu để giới hạn RAM, giữ cùng thứ tự sinh trong mọi lần chạy.
    n = P["samples"][role]
    key = (P["root_seed"], c["layout_id"], c["n_public"], P["streams"][role], 0, 0)
    rng = np.random.default_rng(key)
    fields = ("h_tilde", "g_scalar_tilde", "signal_gain_tilde", "noise_gain_tilde")
    data = {name: [] for name in fields}
    power = 0.
    aligned = True
    for start in range(0, n, 10_000):
        count = min(10_000, n - start)
        block = rt.module("channels").build_bank(dict(c, n_fading=count), layout, rng)
        for name in fields:
            data[name].append(getattr(block, name))
        power += count * block.mean_h_ar_power
        if start == 0:
            expected = np.abs(block.h_ar * block.h_ru[:, 0, :]).sum(axis=1)
            aligned = bool(np.allclose(block.h_tilde[:, 0], expected, atol=1e-12, rtol=1e-13))
        del block
    combined = {name: np.concatenate(parts, axis=0) for name, parts in data.items()}
    for array in combined.values():
        array.setflags(write=False)
    if not aligned:
        raise ArithmeticError("RIS phase alignment at Bob failed")
    return Bank(**combined, mean_h_ar_power=float(power / n), role=role, key=key, aligned=aligned)


def rank_report(bank):
    means = bank.signal_gain_tilde.mean(axis=0)
    strongest = int(np.argmax(means[1:-1]))
    return {"bob_gain": float(means[0]), "strongest_public_id": strongest,
            "max_public_gain": float(means[strongest + 1]),
            "bob_strongest": bool(means[0] > means[strongest + 1])}


def screen(rt, lid, counts):
    counts = tuple(counts)
    if not counts or len(set(counts)) != len(counts):
        raise ValueError("Missing or repeated K")
    rows = []
    for k in counts:
        c, layout = layout_for(rt, lid, k)
        bank = fading(rt, c, layout, "screen")
        rows.append(dict(k=k, entropy=bank.key, receiver_xy=layout.receiver_xy.tolist(), **rank_report(bank)))
    failed = [r["k"] for r in rows if not r["bob_strongest"]]
    return dict(layout_id=lid, profile=PROFILE, accepted=not failed, by_k=rows,
                rejected_k=failed, reason="bob_mean_gain" if failed else None)


def accepted_layouts(rt, first, stop, counts, number, log):
    """Duyệt mã tăng dần, ghi cả bố trí bị loại. Không dùng kết quả PSO để thay bố trí."""
    if not 0 < number <= stop - first:
        raise ValueError("Invalid layout range")
    accepted = []
    for lid in range(first, stop):
        record = screen(rt, lid, counts)
        log(record)
        if record["accepted"]:
            accepted.append(record)
        if len(accepted) == number:
            return accepted
    raise RuntimeError("Ran out of layout IDs in the allotted block")


def search_context(rt, record, k):
    row = next((r for r in record["by_k"] if r["k"] == k), None)
    if not record["accepted"] or record["profile"] != PROFILE or row is None or not row["bob_strongest"]:
        raise ValueError("Need accepted screening record covering this exact K")
    c, layout = layout_for(rt, record["layout_id"], k)
    np.testing.assert_array_equal(row["receiver_xy"], layout.receiver_xy)
    bank = fading(rt, c, layout, "search")
    order = rt.module("channels").public_order(bank)
    order.setflags(write=False)
    return c, layout, bank, order


IMPORT_FILES = {'run_step3b.py': '9caa90a19f21825938c805b1e67871726a305d286c5f7bdacb1f364462d0349e',
                   'run_step4a.py': '5144136420c5edf11262c3f4c2c3c184ebab653d0c1f4a2e0487724f42340953',
                   'run_step4b.py': 'f911a8e4ec1e42c34307a1eb70677c8c6ff464192fbd84bb2593aadb98b30eeb'}
