"""Read frozen T09 inputs and labels for training and validation."""
from pathlib import Path

from physics_data.v2.labels.protocol import DATA, LOCKS, EXPECTED, load_examples
from physics_data.v2.layouts import require
from physics_data.v2.storage import environment, signed, verified
from physics_update.graph import profile_signature
from physics_update.runtime import digest
from compact12.features import specification, normalizer, pack, validate
from physics_update.v2.scenario import P, PROFILE, open_runtime

HERE = Path(__file__).resolve().parent
STEP = HERE.parents[1]
ROOT = HERE.parents[3]
OUT = ROOT / 'results' / 'ris_noma_12' / 'training'
FIG = ROOT / 'figures' / 'ris_noma_12' / 'training'
# Each architecture uses the same three training seeds. The PSO seed
# used to create T09 labels belongs to a different random process.
KINDS = ('gnn', 'mlp')
SEEDS = (7, 17, 27)
RUNS = tuple((kind, seed) for kind in KINDS for seed in SEEDS)
# T11 also considers the first epoch with the smallest validation loss, for six slots per run.
EPOCHS = (20, 50, 100, 150, 200)
LAST = EPOCHS[-1]
# These counts detect accidental use of the larger 15-24-2 encoders.
PARAMS = dict(gnn=23907, mlp=23811)
MODEL = dict(hidden=32, layers=2, mlp_inner=112)
ADAM = dict(lr=0.001, weight_decay=0.0001, betas=[0.9, 0.999], eps=1.e-8)
BATCH = 32
CLIP = 1.


def run_name(kind, seed):
    require((kind, seed) in RUNS, 'Unexpected architecture or seed')
    return f'{kind}_s{seed}'


def validate_rows(rt, rows, split, plan):
    # Reconstruct the expected case IDs in order. Each layout and K contributes eight conditions.
    planned = [f'{g}_c{i:02d}' for g in plan['groups'] if g.startswith(split+'_') for i in range(8)]
    require([row['id'] for row in rows] == planned, f'{split}: cases missing or reordered')
    ids = set()
    counts = {}
    for row in rows:
        graph = row['graph']
        k = validate(rt, graph)
        lid, i = graph['layout_id'], graph['case_index']
        require(k in (2,3,4,5) and graph['split'] == split and
                row['id'] == f'{split}_l{lid:06d}_k{k}_c{i:02d}', 'Graph identity mismatch')
        require((row['label'] is None) == (row['missing_reason'] is not None), 'Label flag mismatch')
        ids.add(lid)
        # Count available labels separately from inputs so
        # a missing label is never treated as zero.
        item = counts.setdefault(str(k), dict(inputs=0, labeled=0))
        item['inputs'] += 1
        item['labeled'] += int(row['label'] is not None)
    require(len(ids) == P['splits'][split]['layouts'] and len(counts) == 4
            and all(group['inputs'] == EXPECTED[split]//4 for group in counts.values()),
            'Incorrect number of layouts or input graphs')
    n = sum(group['labeled'] for group in counts.values())
    require(n > 0, 'No labels available')
    return dict(inputs=len(rows), labeled=n, missing=len(rows)-n, by_k=counts), ids


def read_data():
    require(DATA == ROOT / 'datasets' / 'ris_noma_v2' / 'labels' and OUT.resolve() == OUT
            and FIG.resolve() == FIG and tuple(P['train_seeds']) == SEEDS, 'Unexpected source or path')
    rt = open_runtime(ROOT)
    # T09 stored the selected labels before the independent audit. Only
    # the selection index determines the targets available for training.
    previous = verified(DATA / 'plan' / 'manifest.json')
    selection = verified(LOCKS['selection'] / 'index.json')
    require(previous['stage'] == 'T09' and previous['counts'] == EXPECTED
            and previous['config'] == P and selection['role'] == 'selection'
            and selection['plan_sha256'] == previous['sha256'], 'Missing T09 selection freeze')
    # A text edit in a recorded v2 source file changes
    # its digest, even if it only changes comments.
    for key in previous['sources']:
        require(digest(STEP / key, text=True) == previous['sources'][key], f'Changed core file: {key}')
    rows = {name: load_examples(name) for name in EXPECTED}
    train, a = validate_rows(rt, rows['train'], 'train', previous)
    valid, b = validate_rows(rt, rows['validation'], 'validation', previous)
    require(not (a & b), 'Training and validation layouts overlap')
    # Check the actual T09 counts. The two training cases without labels still have usable inputs.
    require((train['labeled'],valid['labeled'])==(2046,511),
            'Expected the original 2046 train and 511 validation PSO labels. Check T09 folder.')
    # Fit one normalizer on training inputs only. The two architectures and all six runs share it.
    norm = normalizer(rt, [r['graph'] for r in rows['train']])
    require(norm['training_graph_count'] == train['inputs'] == 2048, 'Wrong normalization split')
    recipe = dict(features=specification(), architectures=list(KINDS), seeds=list(SEEDS), model=MODEL, epochs=LAST,
                  milestones=list(EPOCHS), batch_size=BATCH, optimizer='Adam', adam=ADAM,
                  grad_clip=CLIP, loss_weights=dict(mb=32, public_mean=2, s=1),
                  best='first minimum validation weighted loss over epochs 1..200',
                  physical_gradient=False, device='cpu', torch_threads=1, output_delta=0.)
    # Bind the saved training plan to these source files. Resume only with matching code and data.
    sources = [HERE / 'dataset.py', HERE / 'fit.py', STEP / 'physics_train' / 'io.py',
               HERE.parent / 'model.py', HERE.parent / 'features.py', HERE / 'report.py',
               STEP / 'physics_update' / 'models.py', STEP / 'physics_update' / 'v2' / 'learning.py']
    manifest = signed(dict(stage='T10', schema='ris_noma_12_train_v1', profile=PROFILE,
        inputs=selection['splits'], selection_sha256=selection['sha256'], recipe=recipe,
        counts=dict(train=train, validation=valid), frozen_splits=selection['splits'], normalizer_sha256=profile_signature(norm),
        sources={p.relative_to(STEP).as_posix():digest(p, text=True) for p in sources},
        environment=environment(), used_audit_for_filtering=False, test_used=False))
    return rt, manifest, norm, rows


def supervised(rt, rows, norm):
    # The audit measures label quality. Keep all 2,046 selected training targets, including the
    # two that failed the later audit. Validation loss uses 511 targets out of 512 input graphs.
    chosen = [r for r in rows if r['label'] is not None]
    batch = pack(rt, [r['graph'] for r in chosen], norm, [r['label'] for r in chosen])
    # Remove the target before calling the network. It is used only to compute the regression loss.
    target = batch.pop('target')
    return batch, target
