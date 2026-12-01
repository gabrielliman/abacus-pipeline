"""
Lightweight event tracer for profiling sentinel (optimization) execution.

Enabled only when the environment variable ``PZ_TRACE_PATH`` is set; events are appended as JSON lines to that
path. When disabled, every call is a cheap no-op. Timestamps are ``time.perf_counter()`` values relative to the
tracer's creation (seconds), plus one wall-clock anchor in the header event, so traces from different processes
can be aligned with vLLM metrics.

Event kinds:
  - ``header``: wall-clock anchor and free-form metadata
  - ``call``:   one physical-operator invocation on one input (t_submit, t_start, t_end, tokens, model, ...)
  - ``phase``:  a barrier/phase of the optimizer (exec, score, update_frontier, ...) with t0/t1
  - ``mark``:   point events (round start/end, budget exhausted, rollback, ...)
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from typing import Any


class Tracer:
    def __init__(self, path: str | None):
        self.path = path
        self.enabled = path is not None
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        self._fh = None
        if self.enabled:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self._fh = open(path, "a", buffering=1)  # noqa: SIM115 (kept open for the process lifetime)
            self.emit("header", wall_time=time.time(), pid=os.getpid())

    def now(self) -> float:
        return time.perf_counter() - self._t0

    def emit(self, kind: str, **fields: Any) -> None:
        if not self.enabled:
            return
        fields["ev"] = kind
        line = json.dumps(fields, default=str)
        with self._lock:
            self._fh.write(line + "\n")

    @contextmanager
    def phase(self, name: str, **fields: Any):
        if not self.enabled:
            yield
            return
        t0 = self.now()
        try:
            yield
        finally:
            self.emit("phase", name=name, t0=t0, t1=self.now(), **fields)

    def call(self, *, t_submit: float, t_start: float, t_end: float, record_set=None, **fields: Any) -> None:
        """Emit a `call` event, extracting token counts / model / cost from the produced DataRecordSet if given."""
        if not self.enabled:
            return
        stats = {}
        if record_set is not None:
            try:
                ros = list(record_set.record_op_stats)
                stats = {
                    "model": next((s.model_name for s in ros if s.model_name), None),
                    "in_tok": sum((s.input_text_tokens or 0) + (s.input_image_tokens or 0) + (s.input_audio_tokens or 0) for s in ros),
                    "out_tok": sum((s.output_text_tokens or 0) for s in ros),
                    "cost": sum((s.cost_per_record or 0.0) for s in ros),
                    "n_out": len(record_set),
                }
            except Exception:  # tracing must never break execution
                pass
        # the operator runs in the calling (worker) thread: lets `req` events (one per LLM request) be matched to it
        self.emit("call", t_submit=t_submit, t_start=t_start, t_end=t_end, thread=threading.get_ident(), **stats, **fields)


_TRACER: Tracer | None = None
_TRACER_LOCK = threading.Lock()


def get_tracer() -> Tracer:
    """Return the process-wide tracer (re-created if PZ_TRACE_PATH changed)."""
    global _TRACER
    path = os.environ.get("PZ_TRACE_PATH")
    with _TRACER_LOCK:
        if _TRACER is None or _TRACER.path != path:
            _TRACER = Tracer(path)
        return _TRACER
