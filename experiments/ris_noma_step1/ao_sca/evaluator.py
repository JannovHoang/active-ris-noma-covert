"""Cham mot vector y theo Chuong 3, ap dung cho ca AO-SCA va PSO.

y = [m_b, m_1, ..., m_K, s] theo ma nguoi dung. Mang toc do tra theo thu tu SIC.
Chi evaluate(z) dung toa do chuan hoa cua PSO.
"""
import numpy as np

from physics_update.allocations import decode, physical_vector
from physics_update.v2.evaluator import Evaluator as V2Evaluator, decisions, empirical_min
from physics_update.v2.radio import powers
from physics_update.v2.scenario import P, PROFILE
from .bounds import CONFIG, allocation_domain, physical_checks


class Evaluator(V2Evaluator):
    """Dung lai kenh, SINR, thong ke Willie va bo giai Gamma cua ban v2."""

    def __init__(self, rt, c, layout, bank, order, case):
        if bank.role not in ("search", "test"):
            raise ValueError("S01 only accepts a search bank or an independent test bank")
        # Dung lai cac mang kenh da sap theo thu tu SIC cua v2.
        super().__init__(rt, c, layout, bank, order, case)
        # Dong bo can Chuong 3 cho ca bo giai ma hat va bo kiem tra nghiem.
        self.domain = allocation_domain(self.c, layout)
        mb, s = self.domain.array().tolist()
        self.c["bounds"] = {"mb": mb, "s": s}
        # Chi cong bien du phong DEP khi tim kiem.
        self.dep_target = self.xi + P["dep_search_margin"]
        self.qos_target = self.qos + P["qos_search_margin"]

    def for_test(self, bank):
        """Giu nguyen bo tri, thu tu SIC va tinh huong khi chuyen sang kiem dinh."""
        if self.bank.role != "search" or bank.role != "test" or bank.key == self.bank.key:
            raise ValueError("Pair the search with an independent test bank")
        # Giu thu tu SIC da chon tu mau tim kiem khi doi sang mau kiem dinh.
        test = type(self)(self.rt, self.c, self.layout, bank, self.order, self.case)
        if not np.array_equal(self.domain.array(), test.domain.array()):
            raise ValueError("Inconsistent search and test bounds")
        return test

    def evaluate(self, z):
        """Giao dien tuong thich physics_update.v2.search.solve."""
        # Doi vi tri hat z thanh cac ty phan cong suat theo ma nguoi dung.
        return self.evaluate_allocation(decode(z, self.order, self.domain))

    def evaluate_allocation(self, allocation):
        """Cham truc tiep phuong an vat ly. Khong chinh sua nghiem cua bo giai."""
        if self.bank.role != "search":
            raise ValueError("Optimization requires search samples")
        y = physical_vector(allocation, self.k)
        # Tinh Pa, Pr va do loi cong suat RIS tu s.
        p = powers(self.state, y[-1])
        flags = physical_checks(p, y, self.domain)
        # Dung ben thu yeu nhat cua tung luong trong moi mau kenh.
        rb, rates, outage, sic = self._search_metrics(y, p)
        # Dung cac thong ke Willie da tinh truoc de tim DEP Gamma nho nhat.
        gamma, _ = self._gamma(p, y[0])
        dep = gamma["dep_min"]

        # Cong thuc (4.6) cong rieng muc thieu hut QoS cua tung luong.
        parts = {
            "dep": max(0., self.dep_target - dep) / self.dep_target,
            "public_qos": float((np.maximum(0., self.qos_target - rates) / self.qos_target).sum()),
            "bob_outage": max(0., outage - self.outage_max) / self.outage_max,
            "sic": int(not sic),
            "power": sum(not ok for ok in flags.values()),
        }
        violation = sum(parts.values())
        if not np.all(np.isfinite([rb, *rates, outage, dep, violation])):
            raise ArithmeticError("Non-finite search metrics")
        # Cong lai nhieu nen de doi nguong Gamma ve nguong cong suat thu.
        detail = dict(allocation=y.tolist(), dep_min=dep, dep_target=self.dep_target,
                      lambda_w=gamma["shift_star_w"] + self.w_noise,
                      public_rates_sic=rates.tolist(), qos_target=self.qos_target.tolist(),
                      bob_outage=outage, sic=sic, physical=flags, violation_parts=parts,
                      bounds_schema=CONFIG["schema"])
        # Moi thanh phan deu khong am, nen V = 0 khi tat ca dieu kien deu dat.
        return self.outcome(rb, violation, violation == 0., detail)

    def assess(self, allocation):
        """Giu y co dinh, kiem tra tung buoc giai ma va quet nguong thuc nghiem."""
        if self.bank.role != "test":
            raise ValueError("Assessment requires independent test samples")
        y = physical_vector(allocation, self.k)
        p = powers(self.state, y[-1])
        flags = physical_checks(p, y, self.domain)
        # Kiem tra truc tiep tung buoc giai ma tai Bob tren mau moi.
        rb, rates, outage, sic = self._direct_metrics(y, p)
        # Neu d_b hoac mot d_j khong duong, Bob bi gian doan o moi mau.
        if not sic:
            outage = 1.
        # Giu nguyen y va quet nguong tren cac cap cong suat V0, V1.
        emp = empirical_min(*self.observations(y))
        # So sanh DEP thuc nghiem voi xi goc.
        checks = decisions(flags, sic, rates, self.qos, outage, self.outage_max,
                           emp["dep_min"], self.xi)
        return dict(profile=PROFILE, bounds_schema=CONFIG["schema"], layout_id=self.c["layout_id"],
                    k=self.k, **self.case, role=self.bank.role, entropy=self.bank.key,
                    samples=emp["sample_count"], order=self.order.tolist(), allocation=y.tolist(),
                    bob_rate=rb, public_rates_sic=rates.tolist(), bob_outage=outage, power=p,
                    dep_empirical=emp["dep_min"], lambda_empirical_w=emp["lambda_w"],
                    pfa=emp["pfa"], pmd=emp["pmd"], checks=checks,
                    failed=[key for key, ok in checks.items() if not ok], passed=all(checks.values()))
