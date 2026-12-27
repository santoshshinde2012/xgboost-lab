"""Reading and writing results/*.json."""

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class ResultReader(Protocol):
    """Read-only access to saved experiment results."""

    def load(self, name: str) -> Any: ...


class ResultWriter(Protocol):
    """Write access for saving experiment results."""

    def save(self, name: str, payload: Any) -> Path: ...


class ResultStore:
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def save(self, name: str, payload: Any) -> Path:
        self._folder.mkdir(parents=True, exist_ok=True)
        path = self._folder / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2, default=_to_builtin) + "\n")
        return path

    def load(self, name: str) -> Any:
        return json.loads((self._folder / f"{name}.json").read_text())


def _to_builtin(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot store {type(value).__name__} as JSON")
