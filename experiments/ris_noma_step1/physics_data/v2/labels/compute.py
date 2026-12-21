"""T09. Tách ba bộ kênh và không dùng mẫu kiểm định để quyết định nhãn."""
from functools import lru_cache
from pathlib import Path
import numpy as np

from physics_update.v2.scenario import (P, PROFILE, fading, layout_for, open_runtime,
                                        rank_report, search_context)
from physics_update.v2.evaluator import Evaluator
from physics_update.v2.search import choose_label, solve
from ..layouts import require

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ROLES = ('search', 'selection', 'audit')


@lru_cache(maxsize=1)
def runtime():
    # Một bản kênh nền cho mỗi tiến trình. Không nạp trọng số của lần huấn luyện cũ.
    return open_runtime(ROOT)


def search_group(rt, job):
    from physics_update.v2.learning import graph_for
    c, layout, bank, order = search_context(rt, job['record'], job['k'])
    budget = P['pso']['swarm_size'] * P['pso']['sweeps']
    rows = []
    for case in job['record']['cases']:
        ev = Evaluator(rt, c, layout, bank, order, case)
        graph = graph_for(ev, job['split'])
        # Một lần cho mỗi đầu vào, ngay cả khi không tìm được nghiệm hợp lệ.
        pso = solve(ev, P['label_seed'], budget)
        rows.append(dict(case_index=case['case_index'], graph=graph, pso=pso))
    return bank, order, rows


def assess_group(rt, role, job, previous):
    """Chấm mọi ứng viên khi chọn. Chỉ kiểm định các nhãn đã được khóa."""
    require(role in ('selection', 'audit'), 'Unsupported assessment')
    c, layout = layout_for(rt, job['layout_id'], job['k'])
    bank = fading(rt, c, layout, role)
    order = np.asarray(previous['order'], dtype=int)
    rows = []
    for case, old in zip(job['record']['cases'], previous['rows'], strict=True):
        i = case['case_index']
        require(old['case_index'] == i, 'Case order changed')
        if role == 'selection':
            ev = Evaluator(rt, c, layout, bank, order, case)
            candidate = old['pso']
            selected = ev.assess(candidate['allocation'])
            label, reason = choose_label(candidate, selected)
            rows.append(dict(case_index=i, assessment=selected, label=label, missing_reason=reason))
        else:
            # Kể cả khi nhãn trượt kiểm định, tệp nhãn học đã khóa vẫn giữ nguyên.
            result = None
            if old['label'] is not None:
                ev = Evaluator(rt, c, layout, bank, order, case)
                result = ev.assess(old['label'])
            rows.append(dict(case_index=i, assessment=result))
    return bank, order, rows


def group_result(role, job, previous=None):
    rt = runtime()
    require(job['split'] in ('train', 'validation') and job['k'] in (2, 3, 4, 5)
            and job['record']['accepted'] and job['layout_id'] == job['record']['layout_id']
            and len(job['record']['cases']) == 8, 'Invalid development group')
    if role == 'search':
        require(previous is None, 'Unexpected search inputs')
        bank, order, rows = search_group(rt, job)
    else:
        require(role in ROLES and previous['role'] == ROLES[ROLES.index(role)-1]
                and previous['group'] == job['group'], 'Wrong parent group')
        bank, order, rows = assess_group(rt, role, job, previous)
    return dict(profile=PROFILE, role=role, group=job['group'], split=job['split'],
                layout_id=job['layout_id'], k=job['k'], order=order.tolist(),
                entropy=list(bank.key), samples=len(bank.h_tilde), rank=rank_report(bank), rows=rows)
