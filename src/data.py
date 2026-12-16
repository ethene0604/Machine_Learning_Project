import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/Wholesale customers data.csv"
PROCESSED = ROOT / "data/processed"
METRICS = ROOT / "results/metrics"
MODELS = ROOT / "results/models"
FIGURES = ROOT / "results/figures"
CONFIG = ROOT / "configs/experiment.json"
CFG = json.loads(CONFIG.read_text(encoding="utf-8"))
FEATURES = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
AUX = ["Channel", "Region"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_csv(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = table.copy()
    table.insert(0, "run_id", CFG["run_id"])
    table.to_csv(path, index=False, na_rep="NA", lineterminator="\n")


def read_csv(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.empty or not frame.pop("run_id").eq(CFG["run_id"]).all():
        raise ValueError(f"Unexpected run_id in {path.name}")
    return frame


def validate(df):
    if list(df) != AUX + FEATURES or len(df) != 440:
        raise ValueError("Expected the original 440 rows and eight columns")
    if df.isna().any().any() or not all(pd.api.types.is_integer_dtype(t) for t in df.dtypes):
        raise ValueError("Missing or non-integer values")
    if (df[FEATURES] < 0).any().any() or (df[FEATURES].sum(axis=1) == 0).any():
        raise ValueError("Invalid annual spending")
    for col, codes in zip(AUX, [[1, 2], [1, 2, 3]]):
        if not df[col].isin(codes).all():
            raise ValueError(f"Invalid {col}")
    if df.duplicated(FEATURES).any():
        raise ValueError("Duplicate spending records, verify the input version")


def load_raw():
    df = pd.read_csv(RAW)
    validate(df)
    if digest(RAW) != CFG["raw_sha256"]:
        raise ValueError("Raw CSV checksum mismatch")
    df.index = pd.RangeIndex(1, len(df) + 1, name="row_id")
    return df[FEATURES], df[AUX]


def make_split(ids):
    train, _ = train_test_split(ids, test_size=CFG["test_size"], random_state=CFG["seed"])
    train = train.sort_values()
    split = pd.DataFrame({"set": "test", "fold": 0}, index=ids)
    cv = KFold(CFG["folds"], shuffle=True, random_state=CFG["seed"])
    for fold, (_, valid) in enumerate(cv.split(train), start=1):
        split.loc[train[valid], ["set", "fold"]] = ["train", fold]
    return split


def prepare():
    x, aux = load_raw()
    split = make_split(x.index)
    for name, table in [("split", split), ("auxiliary", aux), ("spending", x)]:
        write_csv(PROCESSED / f"{name}.csv", table.reset_index())
    total = x.sum(axis=1)
    write_json(PROCESSED / "audit.json", {
        "run_id": CFG["run_id"], "rows": len(x), "columns": list(aux) + list(x),
        "missing": int(x.join(aux).isna().sum().sum()),
        "duplicates": int(x.join(aux).duplicated().sum()),
        "duplicate_spending": int(x.duplicated().sum()),
        "counts": {c: aux[c].value_counts().sort_index().to_dict() for c in AUX},
        "stats": x.assign(total=total).describe().to_dict(),
        "fold_counts": split.fold.value_counts().sort_index().to_dict(),
    })
    write_json(ROOT / "configs/manifest.json", {
        "run_id": CFG["run_id"], "raw_sha256": digest(RAW),
        "split_sha256": digest(PROCESSED / "split.csv"), "config_sha256": digest(CONFIG),
    })


def load_data():
    x, aux = load_raw()
    manifest = json.loads((ROOT / "configs/manifest.json").read_text(encoding="utf-8"))
    path = PROCESSED / "split.csv"
    if digest(CONFIG) != manifest["config_sha256"] or digest(path) != manifest["split_sha256"]:
        raise ValueError("Changed config or split. Rebuild from prepare.")
    split = read_csv(path).set_index("row_id")
    if not split.equals(make_split(x.index)):
        raise ValueError("Split does not match the registered protocol")
    return x, aux, split


def folds(x, split):
    for i in range(1, CFG["folds"] + 1):
        yield i, x.loc[(split.fold > 0) & (split.fold != i)], x.loc[split.fold == i]
