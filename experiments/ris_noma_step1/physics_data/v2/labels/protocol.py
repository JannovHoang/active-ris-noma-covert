"""Chỉ dùng các mã T07 đã nhận. Khóa dữ liệu của từng giai đoạn trước khi chuyển."""
import json

from physics_update.runtime import digest
from physics_update.v2.scenario import HERE as CORE, P, PROFILE
from ..layouts import COUNTS, RANGES, accepted, load_layouts, require
from ..storage import (check_files, encoded, environment, folder, publish, signed,
                       sources, verified)
from .compute import HERE, ROOT, ROLES

EXPECTED = {'train': 2048, 'validation': 512}
DATA = ROOT / 'datasets' / 'ris_noma_v2' / 'labels'
RESULTS = ROOT / 'results' / 'ris_noma_v2' / 'labels'
LOCKS = {'search': DATA / 'candidates', 'selection': DATA / 'frozen',
         'audit': DATA / 'audited'}


def preflight(rt):
    """Dữ liệu T08 chỉ xác nhận nguồn cấu hình, không cung cấp đầu vào hoặc nhãn."""
    require(rt.repo == ROOT and all(p.resolve() == p for p in (DATA, RESULTS)),
            'Incorrect project root or output redirected')
    snapshot = load_layouts(rt)
    probe = verified(folder(rt, 'results', 'margin_probe') / 'report' / 'summary.json')
    require(probe['stage'] == 'T08' and probe['scope'] == 'margin_probe_only'
            and probe['layouts_sha256'] == snapshot['sha256']
            and probe['attempts'] == 1344 and probe['sources'] == sources('T08'),
            'T08 report and T07 inputs or code do not match')
    require(P['label_seed'] == 101 and P['dep_search_margin'] == .01
            and P['qos_search_margin'] == 0 and P['qos_public'] == .2
            and P['pso']['swarm_size'] == 30 and P['pso']['sweeps'] == 60
            and [P['samples'][x] for x in ROLES] == [10000, 100000, 100000],
            'Unexpected label settings')
    jobs = []
    for split in RANGES:
        for r in accepted(snapshot, split):
            for k in COUNTS:
                lid = r['layout_id']
                jobs.append(dict(group=f'{split}_l{lid:06d}_k{k}', split=split,
                                 layout_id=lid, k=k, record=r))
    counts = {s: sum(len(j['record']['cases']) for j in jobs if j['split'] == s)
              for s in RANGES}
    require(counts == EXPECTED and len(set(j['group'] for j in jobs)) == len(jobs) == 320,
            'Unexpected number of groups or cases')
    src = sources('T08')
    for f in (CORE / 'learning.py', HERE / 'compute.py'):
        src[f.relative_to(CORE.parents[1]).as_posix()] = digest(f, text=True)
    plan = signed(dict(profile=PROFILE, stage='T09', schema='active_ris_noma_labels_v2_1',
                       environment=environment(), layouts_sha256=snapshot['sha256'],
                       probe_sha256=probe['sha256'], sources=src, counts=counts, config=P,
                       groups=[j['group'] for j in jobs], test_generated=False))
    return plan, jobs


def compact(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(',', ':')) + '\n'


def fixed(path, files, read_only=False):
    """Ghi một lần. Nếu có dữ liệu cũ thì so sánh, không thay thế."""
    require(path.resolve() == path, f'Unexpected link at {path}')
    if not path.exists():
        if read_only:
            raise FileNotFoundError(path)
        publish(path, files)
    check_files(path, files)


def register(plan, read_only=False):
    path = DATA / 'plan'
    if not path.exists() and DATA.exists():
        require(not any(p for p in DATA.iterdir() if not p.name.startswith('.writing_')),
                'Label files exist but their T09 plan is missing')
    fixed(path, {'manifest.json': encoded(plan)}, read_only)


def group_path(role, job):
    return DATA / role / job['group']


def read_group(role, job, expected_hash=None):
    path = group_path(role, job) / 'group.json'
    require(path.resolve() == path, f'Redirected label file: {path}')
    block = verified(path)
    require(block['group'] == job['group'] and block['role'] == role
            and (expected_hash is None or block['sha256'] == expected_hash),
            f"Group does not match its freeze: {role}/{job['group']}")
    return block


def parent_group(role, job, previous):
    if role == 'search':
        require(previous is None, 'Search must not receive downstream data')
        return None
    prior = ROLES[ROLES.index(role)-1]
    return read_group(prior, job, previous['groups'][job['group']])


def save_block(role, job, data, plan, previous):
    block = signed(dict(data, plan_sha256=plan['sha256'],
                        previous_sha256=previous['sha256'] if previous else None))
    publish(group_path(role, job), {'group.json': compact(block)})


def check_stage_files(role, jobs, previous, plan):
    """Không lấp chỗ trống bằng một lượt chạy mới sau khi đã khóa."""
    path = DATA / role
    require(path.resolve() == path, f'Unexpected output path: {path}')
    if not path.exists():
        existing = set()
    else:
        existing = {p.name for p in path.iterdir() if not p.name.startswith('.writing_')}
    names = {j['group'] for j in jobs}
    require(existing <= names, f'Unrecognized {role} groups: {existing - names}')
    if LOCKS[role].exists():
        seal = verified(LOCKS[role] / 'index.json')
        require(existing == names and seal['plan_sha256'] == plan['sha256']
                and set(seal['groups']) == names and seal['role'] == role
                and seal['previous_sha256'] == (previous['sha256'] if previous else None),
                f'Frozen {role} is missing records or incompatible')
        return existing, seal
    later = ROLES[ROLES.index(role)+1:]
    require(not any((DATA / r).exists() or LOCKS[r].exists() for r in later)
            and not (RESULTS / 'summary.json').exists(), f'Missing prior freeze for {role}')
    return existing, None


def make_seal(plan, role, jobs, hashes, previous, read_only=False):
    files, splits = {}, {}
    index = {j['group']: hashes[j['group']] for j in jobs}
    # Lập toàn bộ danh sách học sau khi chốt 320 nhóm chọn, trước mẫu kiểm định đầu tiên.
    if role == 'selection':
        from hashlib import sha256
        streams = {s: [] for s in RANGES}
        for job in jobs:
            proposal = parent_group(role, job, previous)
            choice = read_group(role, job, index[job['group']])
            for raw, sel in zip(proposal['rows'], choice['rows'], strict=True):
                i = raw['case_index']
                row = dict(id=f"{job['group']}_c{i:02d}", graph=raw['graph'],
                           label=sel['label'], missing_reason=sel['missing_reason'])
                streams[job['split']].append(compact(row))
        for split, lines in streams.items():
            require(len(lines) == EXPECTED[split], f'Incomplete {split} inputs')
            files[split + '.jsonl'] = text = ''.join(lines)
            splits[split] = dict(inputs=len(lines), sha256=sha256(text.encode()).hexdigest())
    seal = signed(dict(profile=PROFILE, plan_sha256=plan['sha256'], role=role,
                       previous_sha256=previous['sha256'] if previous else None,
                       groups=index, splits=splits))
    files['index.json'] = encoded(seal)
    fixed(LOCKS[role], files, read_only)
    return seal


def load_examples(split):
    """Đọc cho T10. Không lọc theo kết quả kiểm định và không đọc mẫu kiểm định."""
    require(split in EXPECTED, 'Only training and validation are available')
    plan = verified(DATA / 'plan' / 'manifest.json')
    seal = verified(LOCKS['selection'] / 'index.json')
    path = LOCKS['selection'] / (split + '.jsonl')
    require(seal['role'] == 'selection' and seal['plan_sha256'] == plan['sha256']
            and digest(path, text=True) == seal['splits'][split]['sha256'],
            f'Frozen {split} examples have changed')
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines()]
    require(len(rows) == len({r['id'] for r in rows}) == EXPECTED[split] and
            all(r['graph']['split'] == split and r['graph']['profile'] == PROFILE for r in rows),
            f'Invalid split or duplicate inputs in {split}')
    return rows
