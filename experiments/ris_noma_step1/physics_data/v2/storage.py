"""Ghi kết quả riêng của v2. Tệp đã công bố chỉ được đọc và kiểm tra lại."""
import csv
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

from physics_update.runtime import digest, read_json
from physics_update.graph import profile_signature
from physics_update.v2.scenario import HERE as CORE, PROFILE

HERE = Path(__file__).resolve().parent


def folder(rt, area, name):
    if area not in ('results', 'datasets') or name not in ('layouts', 'margin_probe'):
        raise ValueError('Unexpected output folder')
    path = rt.repo / area / 'ris_noma_v2' / name
    if path.resolve() != path:
        raise ValueError(f'Output path redirected: {path}')
    return path


def environment():
    return dict(python=platform.python_version(), system=platform.system(),
                packages={key: version(key) for key in ('numpy', 'scipy', 'torch')})


def sources(stage):
    modules = [CORE / 'scenario.py', CORE / 'config.json', CORE.parent / 'baseline.json',
               HERE / 'layouts.py', HERE / 'storage.py']
    if stage == 'T08':
        modules += [HERE / 'probe.py', CORE / 'search.py', CORE / 'evaluator.py',
                    CORE / 'radio.py', CORE / 'checks.py']
    return {p.relative_to(CORE.parents[1]).as_posix(): digest(p, text=True) for p in modules}


def encoded(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + '\n'


def table(rows):
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def publish(path, files):
    """Hoàn tất cả nhóm trước khi đổi tên. Không ghi đè thư mục đã có."""
    if path.exists() or path.resolve() != path:
        raise FileExistsError(f'Output exists or is redirected: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.writing_', dir=path.parent) as tmp:
        part = Path(tmp) / 'ready'
        part.mkdir()
        for name, content in files.items():
            (part / name).write_text(content, encoding='utf-8', newline='\n')
        part.rename(path)


def signed(payload):
    return dict(payload, sha256=profile_signature(payload))


def verified(path):
    data = read_json(path)
    code = data.pop('sha256')
    if code != profile_signature(data) or data['profile'] != PROFILE:
        raise ValueError(f'Changed data or different model configuration: {path}')
    return dict(data, sha256=code)


def check_files(path, files):
    for name, raw in files.items():
        p = path / name
        if p.resolve() != p or p.read_text(encoding='utf-8-sig') != raw:
            raise ValueError(f'File differs from frozen data: {p}')
