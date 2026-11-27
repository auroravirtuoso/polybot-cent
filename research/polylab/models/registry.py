"""All prediction methods by registry key. Each model module exports ``MODELS: dict[str, type[Model]]``."""
from __future__ import annotations

import importlib

from .base import Model

_MODULES = ["polylab.models.dl_paper", "polylab.models.dl_lit", "polylab.models.classical"]


def all_models() -> dict[str, type[Model]]:
    out: dict[str, type[Model]] = {}
    for mod in _MODULES:
        for key, cls in importlib.import_module(mod).MODELS.items():
            if key in out:
                raise ValueError(f"duplicate model key {key}")
            out[key] = cls
    return out


def get(name: str) -> type[Model]:
    return all_models()[name]


def by_family(family: str) -> list[str]:
    return [k for k, c in all_models().items() if c.family == family]
