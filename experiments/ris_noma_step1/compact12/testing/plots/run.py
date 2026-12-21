"""Build the T14 report from frozen T13 results without running PSO or training."""
from argparse import ArgumentParser
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from plots.data import read_inputs, check


def bundle(d,folder):
    # Select files explicitly to keep unrelated results and local configuration out of the ZIP.
    inputs = ['report/'+x for x in ('controlled_points.csv','controlled_history.csv',
              'controlled_trials.csv','sampled_trials.csv','sampled_by_k.csv','summary.json')]
    inputs += ['protocol/manifest.json','design/layouts.json',d.info['detector']['path']]
    source = {'source/testing/'+name:d.base/name for name in inputs}
    # Include the manifests needed to trace each figure to T10 through T13.
    # The archive excludes model weights and the T09 label files.
    for name in ('training/plan/manifest.json','training/plan/normalizer.json',
                 'training/report/summary.json','selection/report/summary.json',
                 'ablation/report/summary.json'):
        source['source/'+name]=d.base.parent/name
    # Keep training and validation figures separate from independent test figures.
    figures=d.base.parents[2]/'figures'/'ris_noma_12'
    for stem in ('training/H3_training_loss','selection/H4_full_pso'):
        for extension in ('.pdf','.png'):
            p=figures/(stem+extension)
            if p.is_file():
                source['earlier/'+stem+extension]=p
    for name in ('training/report/history.csv','training/report/loss_by_epoch.csv',
                 'selection/report/H4_full_pso.csv','selection/report/budget_by_k.csv',
                 'ablation/report/messages_by_k.csv','ablation/report/comparison_by_k.csv',
                 'selection/models/correction_by_k.csv','training/report/checkpoints.csv'):
        p=d.base.parent/name
        if p.is_file():
            source['earlier/'+name]=p
    files={p.relative_to(folder).as_posix():p for p in sorted(folder.rglob('*')) if p.is_file()}
    files.update(source)
    checksum={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items()}
    meta=dict(stage='T14',features=[12,12,2],budgets=d.info['budgets'],t13=d.info['sha256'],controlled_layout=d.info['controlled_layout'],
              totals=d.info['totals'],selected=d.info['selected'],files=checksum)
    manifest=folder/'manifest.json'
    manifest.write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    files[manifest.name]=manifest
    package=folder/'T14_KET_QUA_12.zip'
    with ZipFile(package,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in files.items():
            z.write(path,name)
    # Reopen the completed ZIP and check its entries against the saved file digests.
    with ZipFile(package) as z:
        check(set(z.namelist())==set(files) and z.testzip() is None,'Output ZIP is incomplete')
        for name,expected in checksum.items():
            check(hashlib.sha256(z.read(name)).hexdigest()==expected,'File changed during export: '+name)
    print('Verified T14_KET_QUA_12.zip (%.2f MiB)' % (package.stat().st_size/1048576),flush=True)


def build(d,output):
    from plots.tables import export_data
    from plots.figures import render, STEMS
    from plots.viewer import page
    output.mkdir(parents=True,exist_ok=True)
    final=output/('T14_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    check(not final.exists(),'Output path exists')
    # Build both language versions in a temporary directory before publishing the complete report.
    with TemporaryDirectory(prefix='_t14_',dir=output) as td:
        work=Path(td)/'out'
        work.mkdir()
        export_data(d,work/'tables')
        # Use the same validated data for the Vietnamese and English outputs.
        for lang,description in [('vi','Vietnamese'),('en','English')]:
            print(f'T14: {description} tables, figures and offline report ...',flush=True)
            folder=work/lang
            folder.mkdir()
            render(d,folder,lang)
            page(d,work,lang)
            for stem in STEMS:
                for ext,magic in [('png',b'\x89PNG'),('pdf',b'%PDF')]:
                    with (folder/(stem+'.'+ext)).open('rb') as stream:
                        check(stream.read(4)==magic,'Incomplete plot: '+stem)
            check(len(list(folder.glob('*.tex')))==10,'Missing table fragments')
        bundle(d,work)
        work.rename(final)
    return final


def main():
    parser=ArgumentParser(description='T14: read saved T13 data. No training, PSO or new fading.')
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build',action='store_true',help='Check T13 and write a new report folder')
    mode.add_argument('--check',action='store_true',help='Check T13 without writing output')
    args=parser.parse_args()
    check(HERE.parts[-5:]==('experiments','ris_noma_step1','compact12','testing','plots'),
          'Expected experiments/ris_noma_step1/compact12/testing/plots/run.py')
    root=HERE.parents[4]
    base=root/'results'/'ris_noma_12'/'testing'
    print('Python:',sys.executable)
    print('T14: checking T13 records in',base,flush=True)
    d=read_inputs(base)
    print('Controlled layout:',d.info['controlled_layout'])
    print(f"T13 OK: {d.info['assessments']} assessments, {len(d.points)} controlled rows, "
          f"{len(d.by_k)} sampled summaries. No pooled rate across cases.")
    print('Willie: empirical and Gamma thresholds checked.')
    # The check mode stops before creating a new report directory.
    if args.check:
        print('T14 CHECK PASSED')
        return
    folder=build(d,root/'figures'/'ris_noma_12'/'testing')
    print('8 figures x 2 languages x 2 formats. 20 LaTeX fragments.')
    print(folder/'index.html')
    print(folder/'T14_KET_QUA_12.zip')
    print('T14 FIGURES COMPLETE')


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,ImportError,IndexError) as exc:
        raise SystemExit(f'T14 STOPPED: {type(exc).__name__}: {exc}\nCheck the T13 files and path. '
                         'Do not delete or replace existing results.') from exc
