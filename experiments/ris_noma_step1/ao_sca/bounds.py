"""Mien dong cua (m_b, s) o Chuong 3. Khong dich cac dau mut."""
from pathlib import Path

import numpy as np

from physics_update.radio import Domain, Interval, RadioState
from physics_update.runtime import read_json
from physics_update.v2.scenario import P, PROFILE

# Kiem tra cau hinh vat ly dung chung voi ban PSO goc.
CONFIG = read_json(Path(__file__).with_name("config.json"))
if PROFILE != CONFIG["physics_profile"]:
    raise ValueError("Unexpected v2 physical configuration. Check physics_update/v2/config.json.")


def allocation_domain(c, layout):
    """Tinh (3.12) va can m_b cho cac luong cong khai co cung yeu cau QoS."""
    state = RadioState.from_config(c, layout)
    k = c["n_public"]
    req = c["requirements"]
    qos = np.asarray(req["qos_public"], float)
    if (k not in range(2, 7) or qos.shape != (k,) or not np.all(np.isfinite(qos))
            or not np.all(qos == qos[0]) or qos[0] <= 0):
        raise ValueError("Expected K=2..6 and one common positive public QoS")
    target = float(req["target_bob"])
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Invalid target rate at Bob")

    # Tinh t_b cung cach voi bo kiem tra SIC de d_b = 0 tai can duoi.
    mb_low = float(state.kappa2 * np.expm1(np.log(2.) * target))
    # Lay can chat hon giua gioi han 1/2 va dieu kien QoS cua K luong.
    qos_cap = float((1. + state.kappa2) * np.exp2(-k * qos[0]) - state.kappa2)
    mb_high = min(0.5, qos_cap)

    # Phan tu dau tien cua loss_ru ung voi Bob.
    loss_rb = float(layout.loss_ru[0])
    # Doi cong suat nhieu tai Bob tu dBm sang W.
    noise_b = 10. ** ((float(c["noise_dbm"]["bob"]) - 30.) / 10.)
    p0, n = state.p0_w, state.n
    # Khi P0 <= Pa_max, gioi han cua Alice khong lam tang can duoi cua s.
    if not (0. < p0 <= P["alice_max_w"]):
        raise ValueError("Chapter 3 assumes P0 <= the nominal Alice power limit")
    if not np.isfinite(loss_rb) or loss_rb <= 0. or not np.isfinite(noise_b) or noise_b <= 0.:
        raise ValueError("Invalid RIS-to-Bob path loss or receiver noise")
    # Tu QoS trung binh cua moi luong cong khai, suy ra can duoi cua s.
    s_low = float(np.expm1(np.log(2.) * qos[0]) * noise_b * loss_rb / (n * p0))
    # Cong suat RIS va do loi moi phan tu cung gioi han s.
    ris_cap = P["ris_max_w"] / p0
    gn = P["rho2_max"] * n
    gain_cap = gn * (p0 + state.loss_ar * state.noise_r_w) / (p0 * (state.loss_ar + gn))
    s_high = min(ris_cap, gain_cap)
    if not (0. < s_low <= s_high < 1. and 0. <= mb_low <= mb_high <= 0.5):
        raise ValueError("Empty or invalid Chapter 3 power domain")
    info = dict(mb_L=mb_low, mb_U=mb_high, qos_upper=qos_cap, s_L=s_low, s_U=s_high,
                ris_upper=ris_cap, gain_upper=gain_cap, loss_rb=loss_rb, noise_b_w=noise_b)
    return Domain(Interval(mb_low, mb_high), Interval(s_low, s_high), info)


def physical_checks(p, y, domain):
    """Sau dieu kien cong suat. SIC, QoS, gian doan va DEP duoc cham sau."""
    mb, s = float(y[0]), float(y[-1])
    # Chi bu sai so lam tron cho cong suat tinh lai, giu nguyen hai can.
    tol = 32 * np.finfo(float).eps
    return {
        # s la ty phan cap cho RIS nen khong tham gia tong cac ty phan cua Alice.
        "simplex": bool(np.all(y[:-1] >= 0) and abs(y[:-1].sum() - 1.) <= 1e-12),
        "mb": domain.mb.lower <= mb <= domain.mb.upper,
        "s": domain.s.lower <= s <= domain.s.upper,
        "alice": bool(p["pa_nominal_w"] <= P["alice_max_w"] * (1. + tol)),
        "ris": bool(p["pr_nominal_w"] <= P["ris_max_w"] * (1. + tol)),
        "element": bool(p["rho2"] <= P["rho2_max"] * (1. + tol)),
    }
