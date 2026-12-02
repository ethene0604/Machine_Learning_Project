"""Package B deliverables, excluding caches, C inputs and this output archive."""
import csv
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent


def main():
    roots = ['src', 'configs', 'data', 'results', 'docs', 'tests']
    files = [p for folder in roots for p in (ROOT / folder).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    files += [ROOT / f for f in ['main.py', 'plot_svm.py', 'README.md', 'requirements.txt',
                                 'index.md', 'package_delivery.py', '机器学习课程项目方案.docx']]
    inventory = ROOT / 'docs/artifact_manifest.csv'
    files = sorted(set(files) - {inventory})
    with inventory.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['path', 'bytes', 'sha256'])
        for path in files:
            writer.writerow([path.relative_to(ROOT).as_posix(), path.stat().st_size,
                             hashlib.sha256(path.read_bytes()).hexdigest()])
    output = ROOT / 'B_delivery.zip'
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files + [inventory]:
            archive.write(path, path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Archive integrity failure.')
    print(f'{output} ({output.stat().st_size:,} bytes)')


if __name__ == '__main__':
    main()
