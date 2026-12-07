"""Incremental JSONL sink: flush each finished sample immediately."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


class RecordSink:
    """Append-only jsonl writer with live summary refresh."""

    def __init__(self, path: Path, summary_path: Optional[Path] = None):
        self.path = Path(path)
        self.summary_path = Path(summary_path) if summary_path else None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = self.path.open("a", encoding="utf-8")
        self.records: List[Dict[str, Any]] = []

    def write(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()
            self.records.append(record)

    def write_many(self, records: Iterable[Dict[str, Any]]) -> None:
        for rec in records:
            self.write(rec)

    def close(self) -> None:
        with self._lock:
            self._fh.flush()
            self._fh.close()

    def __enter__(self) -> "RecordSink":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
