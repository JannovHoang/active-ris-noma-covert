"""Prepare T11 predictions for all 512 validation inputs, including the unlabeled case."""
from pathlib import Path

from physics_data.v2.labels.protocol import DATA, LOCKS, fixed, load_examples
from physics_data.v2.layouts import COUNTS, accepted, load_layouts, require
from physics_data.v2.storage import encoded, environment, signed, verified
from physics_update.graph import profile_signature
from physics_update.runtime import digest, read_json
from physics_update.v2.radio import calibrated
from physics_update.v2.scenario import P, PROFILE, open_runtime

HERE = Path(__file__).resolve().parent
STEP = HERE.parents[1]
ROOT = HERE.parents[3]
OUT = ROOT / 'results' / 'ris_noma_12' / 'selection'
TRAIN = OUT.parent / 'training'
KINDS = ('gnn', 'mlp')
SHORT = ('short', 'gnn_pso', 'mlp_pso')
# Full PSO uses 30 particles over 60 sweeps. Each short budget counts evaluations per seed.
FULL = 1800
BUDGETS = tuple(P['short_budgets'])
SEEDS = tuple(P['evaluation_seeds'])
DELTAS = tuple(P['deltas'])


def variant(ref, delta):
    # Keep the checkpoint slot in the ID even if the best epoch is also a saved milestone.
    return f"{ref['kind']}_s{ref['seed']}_{ref['slot']}_d{round(delta*10000):04d}"


def training_inputs():
    from compact12.train.dataset import RUNS, OUT as train_out
    from compact12.train.fit import cpu
    from compact12.train.report import check_fit
    cpu()
    require(OUT.resolve() == OUT and train_out == TRAIN and TRAIN.resolve() == TRAIN, 'Wrong T10/T11 path')
    rt = open_runtime(ROOT)
    layouts = load_layouts(rt)
    t9 = verified(DATA / 'plan' / 'manifest.json')
    frozen = verified(LOCKS['selection'] / 'index.json')
    t10 = verified(TRAIN / 'plan' / 'manifest.json')
    norm = read_json(TRAIN / 'plan' / 'normalizer.json')
    summary = verified(TRAIN / 'report' / 'summary.json')
    # Follow the saved links from T09 selection to the T10 normalizer and all six training runs.
    require(t9['stage'] == 'T09' and t9['layouts_sha256'] == layouts['sha256'] and
            t9['config'] == P and frozen['plan_sha256'] == t9['sha256'] and
            frozen['sha256'] == t10['selection_sha256'] == summary['selection_sha256'] and
            profile_signature(norm) == t10['normalizer_sha256'] == summary['normalizer_sha256'] and
            t10['sha256'] == summary['plan_sha256'] and summary['stage'] == 'T10' and
            t10['environment'] == environment() and t10['counts'] == summary['counts'] and
            not summary['test_used'] and not summary['used_audit_for_filtering'] and
            summary['history_rows'] == 1206 and norm['training_graph_count'] == 2048,
            'T07, T09 and T10 do not match')
    for source in (t9, t10):
        for key, value in source['sources'].items():
            path = STEP / key
            require(path.resolve().is_relative_to(STEP) and digest(path, text=True) == value,
                    f'Changed source before T11: {key}')
    refs = [ref for k, s in RUNS for ref in check_fit(t10, k, s)['checkpoints']]
    require(refs == summary['checkpoints'] and len(refs) == 36, 'Inconsistent T10 checkpoints')
    # Physical evaluation needs the scenario and a proposed allocation. It
    # can include the validation case that lacks a PSO regression target.
    data = load_examples('validation')
    items = sorted(accepted(layouts, 'validation'), key=lambda r: r['layout_id'])
    ids = [f"validation_l{r['layout_id']:06d}_k{k}_c{i:02d}"
           for r in items for k in COUNTS for i in range(8)]
    require(len(items) == 16 and len(data) == 512 and [r['id'] for r in data] == ids and
            sum(r['label'] is not None for r in data) == summary['counts']['validation']['labeled'],
            'Need all 512 validation inputs in their original order')
    return rt, t10, norm, summary, data, items


def prepare():
    """Evaluate each checkpoint once and reuse its raw predictions for every calibration."""
    import torch
    from compact12.train.report import load_checkpoint
    from compact12.features import pack
    rt, t10, norm, summary, data, items = training_inputs()
    graphs = [row['graph'] for row in data]
    batch = pack(rt, graphs, norm)
    raw = rt.module('multik_graph').unpack_predictions
    variants, outputs = {}, []
    # There are 32 cases per layout. Each block of eight uses the same K and SIC order.
    for i, g in enumerate(graphs):
        r, k = items[i//32], COUNTS[(i//8) % 4]
        require((g['layout_id'], g['case_index'], g['n_public']) == (r['layout_id'], i%8, k),
                'Validation graph identity mismatch')
        outputs.append(dict(id=data[i]['id'], has_label=data[i]['label'] is not None,
                            bounds=g['physical_bounds'], allocations={}))
    for ref in summary['checkpoints']:
        model = load_checkpoint(rt, t10, ref)
        with torch.inference_mode():
            values = raw(model(**batch).numpy(), graphs)
        # Delta takes values 0, 0.005 and 0.01. Start each adjustment from the same raw prediction.
        for delta in DELTAS:
            vid = variant(ref, delta)
            require(vid not in variants, 'Duplicate candidate ID')
            variants[vid] = dict(ref, id=vid, delta=delta)
            for row, y in zip(outputs, values, strict=True):
                # Reduce m_b by delta down to its lower bound. Keep s fixed and redistribute
                # 1 - m_b among the public streams in their original proportions.
                row['allocations'][vid] = calibrated(y, delta, row['bounds']).tolist()
    jobs = []
    for r in items:
        for k in COUNTS:
            start = 8*len(jobs)
            order = graphs[start]['order']
            require(all(g['order'] == order for g in graphs[start:start+8]), 'Inconsistent SIC order')
            lid = r['layout_id']
            jobs.append(signed(dict(profile=PROFILE, group=f'l{lid:06d}_k{k}', layout_id=lid, k=k,
                       record=r, order=order, rows=outputs[start:start+8])))
    # Two architectures x 3 training seeds x 6 slots x 3 deltas give 108 configurations.
    # The 64 jobs group 16 layouts by four values of K for a total of 55,296 assessments.
    require(len(variants) == 108 and len(jobs) == 64 and SEEDS == (101,202,303) and
            BUDGETS == (150,300,450) and DELTAS == (0,.005,.01) and
            P['samples']['budget'] == P['samples']['model'] == 100000,
            'Unexpected selection design')
    plan = signed(dict(profile=PROFILE, stage='T11', schema='ris_noma_12_selection_v1',
        training_sha256=t10['sha256'], report_sha256=summary['sha256'],
        normalizer_sha256=t10['normalizer_sha256'], environment=environment(),
        config=P, variants=variants, groups={j['group']:j['sha256'] for j in jobs},
        budget_layout_ids=[r['layout_id'] for r in items[:4]], split='validation', test_used=False,
        model_samples=100000, budget_samples=100000, n_validation=len(data),
        n_unlabeled=sum(not row['has_label'] for row in outputs), min_rate_fraction=.98,
        rank_order=['max_passed','max_covered_k','max_worst_mean_if_all_k',
                    'min_validation_loss','min_delta','earliest_epoch','min_seed','id'],
        fallback_budget=450, full_budget=FULL))
    return rt, plan, jobs


def freeze(plan, jobs, read_only=False):
    # Save every candidate before scoring, so later physics checks can replay its exact input.
    files = {'manifest.json':encoded(plan)}
    for job in jobs:
        files[job['group']+'.json'] = encoded(job)
    fixed(OUT / 'proposals', files, read_only)
