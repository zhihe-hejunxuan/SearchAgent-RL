"""Load the E05 adapter config from ``E05_ADAPTER_CONFIG``."""

import json
import os

_CACHE = {}


def adapter_config_path():
    return os.environ.get("E05_ADAPTER_CONFIG") or ""


def adapter_enabled():
    return bool(adapter_config_path())


def load_config():
    path = adapter_config_path()
    if not path:
        raise RuntimeError("E05_ADAPTER_CONFIG is not set")
    cached = _CACHE.get(path)
    if cached is not None:
        return cached
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    _CACHE[path] = data
    return data
