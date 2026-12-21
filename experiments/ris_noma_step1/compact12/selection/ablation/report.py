"""Compare raw and calibrated predictions and summarize validation outcomes by K."""
from math import fsum, isclose

from physics_data.v2.labels.protocol import fixed
from physics_data.v2.layouts import COUNTS, require
from physics_data.v2.storage import encoded, signed, table
from physics_update.v2.scenario import PROFILE
from .experiment import OUT


def mean(values):
    return fsum(values)/len(values) if values else None


def row_for(job, item, pair):
    on, off = pair['on'], pair['off']
    row = dict(id=item['id'], layout_id=job['layout_id'], k=job['k'], has_label=item['has_label'],
               case_index=on['case_index'], power_dbm=on['power_dbm'], xi=on['xi'])
    # Calibration can change the size of a discrepancy. Measure it at both stages.
    for stage in ('raw','final'):
        a, b = item[stage]['on'], item[stage]['off']
        d = [abs(x-y) for x,y in zip(a,b,strict=True)]
        row[stage+'_changed'] = a != b
        row[stage+'_abs_max'] = max(d)
        row[stage+'_mb_abs'] = d[0]
        row[stage+'_public_abs_max'] = max(d[1:-1])
        row[stage+'_s_abs'] = d[-1]
    for mode, a in (('on',on),('off',off)):
        for key in ('passed','bob_rate','dep_empirical','dep_gamma','bob_outage'):
            row[key+'_'+mode] = a[key]
        row['min_public_rate_'+mode] = min(a['public_rates_sic'])
        row['failed_'+mode] = '|'.join(a['failed'])
        row['mb_'+mode], row['s_'+mode] = a['allocation'][0], a['allocation'][-1]
    row['both_passed'] = on['passed'] and off['passed']
    row['rate_off_minus_on_if_both'] = off['bob_rate'] - on['bob_rate'] if row['both_passed'] else None
    return row


def summarize(k, rows):
    subset = [r for r in rows if r['k'] == k]
    require(len(subset) == 128, 'Incomplete K group')
    # Per-mode conditional rates use each mode's own successful trials.
    rates = {m:[r['bob_rate_'+m] for r in subset if r['passed_'+m]] for m in ('on','off')}
    # The paired difference uses only the intersection of the two sets of successes.
    paired = [r['rate_off_minus_on_if_both'] for r in subset if r['both_passed']]
    a, b = len(rates['on']), len(rates['off'])
    return dict(k=k, inputs=len(subset), passed_on=a, passed_off=b, passed_both=len(paired),
                passed_on_only=a-len(paired), passed_off_only=b-len(paired),
                pass_fraction_on=a/len(subset), pass_fraction_off=b/len(subset),
                mean_bob_rate_pass_on=mean(rates['on']), mean_bob_rate_pass_off=mean(rates['off']),
                mean_rate_off_minus_on_if_both=mean(paired),
                raw_changed=sum(r['raw_changed'] for r in subset),
                final_changed=sum(r['final_changed'] for r in subset),
                max_abs_raw=max(r['raw_abs_max'] for r in subset),
                max_abs_final=max(r['final_abs_max'] for r in subset),
                max_abs_mb=max(r['final_mb_abs'] for r in subset),
                max_abs_public=max(r['final_public_abs_max'] for r in subset),
                max_abs_s=max(r['final_s_abs'] for r in subset),
                max_abs_dep=max(abs(r['dep_empirical_on']-r['dep_empirical_off']) for r in subset))


def display_inputs(meta,jobs):
    ref = meta['selected']['checkpoint']
    print(f"T11 GNN: seed {ref['seed']}, epoch {ref['epoch']}, delta {meta['selected']['delta']}")
    print(f"Validation only: {meta['cases']} cases, {meta['unlabeled']} unlabeled. No PSO or training.")
    for i in (1,2):
        stats = [s for s in meta['message_statistics'] if s['layer'] == i]
        # Count actual edges. A nonzero vector alone does not establish an effect on predictions.
        n = sum(r['edges'] for r in stats)
        nonzero = sum(r['nonzero_vectors'] for r in stats)
        print(f"Layer {i}: nonzero messages {nonzero}/{n}, "
              f"max |message|={max(r['message_abs_max'] for r in stats):.9g}, "
              f"max |hidden change|={max(r['hidden_change_abs_max'] for r in stats):.9g}")
    for mode in ('raw','final'):
        count = sum(p[mode]['on'] != p[mode]['off'] for j in jobs for p in j['rows'])
        print(f"Changed allocations ({mode}): {count}/{meta['cases']}", flush=True)


def finish(meta,jobs,blocks,read_only):
    rows = [row_for(job,item,pair) for job,block in zip(jobs,blocks,strict=True)
            for item,pair in zip(job['rows'],block['rows'],strict=True)]
    require(len(rows) == len({r['id'] for r in rows}) == 512, 'Repeated or missing case')
    by_k = [summarize(k,rows) for k in COUNTS]
    # Check the active GNN against the original validation totals for every K.
    for r in by_k:
        previous = meta['selected']['by_k'][str(r['k'])]
        x, y = previous['mean_bob_rate_pass'], r['mean_bob_rate_pass_on']
        require(r['passed_on'] == previous['passed'] and
                (x == y or (x is not None and y is not None and isclose(x,y,rel_tol=1.e-13))),
                'With messages on, the scores must reproduce T11')
    on = sum(r['passed_on'] for r in by_k)
    off = sum(r['passed_off'] for r in by_k)
    require(on == meta['selected']['passed'], 'Wrong T11 pass count')
    summary = signed(dict(profile=PROFILE, stage='T12', split='validation', test_used=False,
        plan_sha256=meta['sha256'], t11_sha256=meta['t11_sha256'], gnn_id=meta['selected']['id'],
        inputs=len(rows), physical_assessments=2*len(rows), samples_per_group=meta['samples_per_group'],
        raw_changed=sum(r['raw_changed'] for r in by_k), final_changed=sum(r['final_changed'] for r in by_k),
        max_abs_raw=max(r['max_abs_raw'] for r in by_k), max_abs_final=max(r['max_abs_final'] for r in by_k),
        passed_on=on, passed_off=off, changed_pass=sum(r['passed_on_only']+r['passed_off_only'] for r in by_k),
        rate_unit='bit/s/Hz', delta_direction='off minus on', by_k=by_k,
        groups={b['group']:b['sha256'] for b in blocks}))
    fixed(OUT/'report', {'summary.json':encoded(summary),
        'comparison_by_k.csv':table(by_k), 'messages_by_k.csv':table(meta['message_statistics']),
        'cases.csv':table(rows)}, read_only)

    def fmt(rate):
        return 'NA' if rate is None else f'{rate:.9g}'

    print('Paired validation. Bob rate in bit/s/Hz, averaged on passes only.')
    for r in by_k:
        print(f"K={r['k']}: ON {r['passed_on']}/{r['inputs']} rate={fmt(r['mean_bob_rate_pass_on'])}"
              f" | OFF {r['passed_off']}/{r['inputs']} rate={fmt(r['mean_bob_rate_pass_off'])}")
    print(f"Changed predictions: raw {summary['raw_changed']}/512, calibrated {summary['final_changed']}/512")
    print(f"Passed with messages ON: {on}/512. OFF: {off}/512.")
    print(f"Changed pass decisions: {summary['changed_pass']}/512")
    print(f"Max absolute change: raw={summary['max_abs_raw']:.10g}, final={summary['max_abs_final']:.10g}")
    print(OUT/'report'/'summary.json')
