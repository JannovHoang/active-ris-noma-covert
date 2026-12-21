"""T14. Chạy sau T13, từ thư mục physics_benchmark/v2/plots. Không gọi mô phỏng."""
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
    # Danh sách tường minh, không lấy các thư mục dữ liệu khác hoặc tệp cấu hình cá nhân.
    inputs = ['report/'+x for x in ('controlled_points.csv','controlled_history.csv',
              'controlled_trials.csv','sampled_trials.csv','sampled_by_k.csv','summary.json')]
    inputs += ['protocol/manifest.json','design/layouts.json',d.info['detector']['path']]
    source = {'source/testing/'+name:d.base/name for name in inputs}
    # Hai hình cũ là hình riêng về huấn luyện và xác thực. Không dùng để vẽ số liệu kiểm thử.
    figures=d.base.parents[2]/'figures'/'ris_noma_v2'
    for stem in ('training/H3_training_loss','selection/H4_full_pso'):
        for extension in ('.pdf','.png'):
            p=figures/(stem+extension)
            if p.is_file():
                source['earlier/'+stem+extension]=p
    for name in ('training/report/history.csv','training/report/loss_by_epoch.csv',
                 'selection/report/H4_full_pso.csv','selection/report/budget_by_k.csv',
                 'ablation/report/messages_by_k.csv'):
        p=d.base.parent/name
        if p.is_file():
            source['earlier/'+name]=p
    files={p.relative_to(folder).as_posix():p for p in sorted(folder.rglob('*')) if p.is_file()}
    files.update(source)
    checksum={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items()}
    meta=dict(stage='T14',t13=d.info['sha256'],controlled_layout=d.info['controlled_layout'],
              totals=d.info['totals'],selected=d.info['selected'],files=checksum)
    manifest=folder/'manifest.json'
    manifest.write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    files[manifest.name]=manifest
    package=folder/'T14_KET_QUA.zip'
    with ZipFile(package,'x',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in files.items():
            z.write(path,name)
    with ZipFile(package) as z:
        check(set(z.namelist())==set(files) and z.testzip() is None,'Output ZIP is incomplete')
        for name,expected in checksum.items():
            check(hashlib.sha256(z.read(name)).hexdigest()==expected,'File changed during export: '+name)
    print('Verified T14_KET_QUA.zip (%.2f MiB)' % (package.stat().st_size/1048576),flush=True)


def build(d,output):
    from plots.tables import export_data
    from plots.figures import render, STEMS
    from plots.viewer import page
    output.mkdir(parents=True,exist_ok=True)
    final=output/('T14_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    check(not final.exists(),'Output path exists')
    with TemporaryDirectory(prefix='_t14_',dir=output) as td:
        work=Path(td)/'out'
        work.mkdir()
        export_data(d,work/'tables')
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
    check(HERE.parts[-5:]==('experiments','ris_noma_step1','physics_benchmark','v2','plots'),
          'Expected experiments/ris_noma_step1/physics_benchmark/v2/plots/run.py')
    root=HERE.parents[4]
    base=root/'results'/'ris_noma_v2'/'testing'
    print('Python:',sys.executable)
    print('T14: checking T13 records in',base,flush=True)
    d=read_inputs(base)
    print('Controlled layout:',d.info['controlled_layout'])
    print(f"T13 OK: {d.info['assessments']} assessments, {len(d.points)} controlled rows, "
          f"{len(d.by_k)} sampled summaries. No pooled rate across cases.")
    print('Willie: empirical and Gamma thresholds checked.')
    if args.check:
        print('T14 CHECK PASSED')
        return
    folder=build(d,root/'figures'/'ris_noma_v2'/'testing')
    print('8 figures x 2 languages x 2 formats. 20 LaTeX fragments.')
    print(folder/'index.html')
    print(folder/'T14_KET_QUA.zip')
    print('T14 FIGURES COMPLETE')


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError,ImportError,IndexError) as exc:
        raise SystemExit(f'T14 STOPPED: {type(exc).__name__}: {exc}\nCheck the T13 files and path. '
                         'Do not delete or replace existing results.') from exc
