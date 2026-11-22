"""Output sinks: where ``OutputRecord``s go.

Stage: 9 (supervisor & output).
Inputs: ``OutputRecord``.
Outputs: JSON lines on disk (pass 1). Constraint C5 (small, offline-friendly output).

Why it exists:
    All output passes through one ``OutputSink`` interface, so later passes can
    add SQLite storage or store-and-forward sync without touching the pipeline
    core (extension point, pass 5).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from types import TracebackType

from facevitals.core.log import get_logger
from facevitals.core.registry import OUTPUT_SINKS
from facevitals.core.types import OutputRecord

_log = get_logger("supervisor")


class OutputSink(ABC):
    """Interface for output record consumers."""

    @abstractmethod
    def write(self, record: OutputRecord) -> None: ...

    def close(self) -> None:  # noqa: B027 - optional hook, default no-op
        """Flush and release resources."""

    def __enter__(self) -> OutputSink:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


@OUTPUT_SINKS.register("jsonl")
class JsonLinesSink(OutputSink):
    """Writes one compact JSON object per line, e.g.

    {"t": 12.0, "id": 3, "hr": 72.4, "conf": 0.81, "flags": ["OK"], "rois": "F+LC"}
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", encoding="utf-8")  # noqa: SIM115 - closed in close()
        self.n_written = 0
        _log.info("Writing output records to %s", self.path)

    def write(self, record: OutputRecord) -> None:
        self._fh.write(json.dumps(record.to_json_dict(), separators=(",", ":")) + "\n")
        self.n_written += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()
            _log.info("Closed %s (%d records)", self.path, self.n_written)
