from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FEATURES = [
    'Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength', 'AspectRation',
    'Eccentricity', 'ConvexArea', 'EquivDiameter', 'Extent', 'Solidity',
    'roundness', 'Compactness', 'ShapeFactor1', 'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4',
]
DROP_FEATURES = ['EquivDiameter', 'Solidity', 'ShapeFactor3']
FEATURES_13 = [f for f in FEATURES if f not in DROP_FEATURES]
CLASSES = ['BARBUNYA', 'BOMBAY', 'CALI', 'DERMASON', 'HOROZ', 'SEKER', 'SIRA']
MODEL_IDS = ['dummy', 'lr', 'svm', 'rf', 'svm_tuned']
RAW = ROOT / 'data/raw/DryBeanDataset/Dry_Bean_Dataset.xlsx'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding='utf-8', float_format='%.17g')
