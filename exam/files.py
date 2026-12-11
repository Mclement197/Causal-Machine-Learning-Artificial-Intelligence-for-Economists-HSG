"""Small, atomic, strict-JSON artifacts."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def json_value(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(f"Not a JSON value: {type(v)}")


def write_json(path, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, default=json_value, indent=2)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(text + "\n")
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
