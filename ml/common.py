"""Small configuration and run-file helpers."""
import json
from pathlib import Path

import yaml


def merge(base, update):
    result = dict(base)
    for key, value in update.items():
        result[key] = merge(result.get(key, {}), value) if isinstance(value, dict) else value
    return result


def load_config(path):
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    parent = config.pop("extends", None)
    return merge(load_config(path.parent / parent), config) if parent else config


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)
