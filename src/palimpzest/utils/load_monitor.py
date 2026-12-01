"""
Process-wide monitor of LLM request latency per model, used by the adaptive pipelined MAB to detect contention.

Every LLM request reports (model, duration, input tokens, output tokens). Latency is normalized by a crude work
estimate (one unit + 1 per OUT_TOKENS_PER_UNIT output tokens + 1 per IN_TOKENS_PER_UNIT input tokens: decoding
dominates, prefill is ~20x cheaper per token), so that long and short requests are comparable. A model's inflation
is the median normalized latency of its most recent requests divided by a baseline: the median normalized latency
of the requests that started with the fewest concurrent requests of that model (the lowest concurrency level with
enough samples). Comparing medians keeps the natural (heavy-tailed) latency spread from looking like contention:
~1 when the model has headroom, >1 when concurrent requests slow each other.
"""
from __future__ import annotations

import threading
from collections import deque

OUT_TOKENS_PER_UNIT = 100.0
IN_TOKENS_PER_UNIT = 2000.0
RECENT = 8
MIN_SAMPLES = 5
HISTORY = 400


class LoadMonitor:
    def __init__(self):
        self._lock = threading.Lock()
        self._recent: dict[str, deque] = {}
        self._history: dict[str, deque] = {}
        self._inflight: dict[str, int] = {}

    def begin(self, model_id: str) -> int:
        """A request of model_id starts; returns the number of its requests in flight, including this one."""
        with self._lock:
            k = self._inflight.get(model_id, 0) + 1
            self._inflight[model_id] = k
            return k

    def end(self, model_id: str) -> None:
        with self._lock:
            self._inflight[model_id] = max(0, self._inflight.get(model_id, 1) - 1)

    @staticmethod
    def normalized(duration: float, in_tok: float, out_tok: float) -> float:
        return duration / (1.0 + (out_tok or 0) / OUT_TOKENS_PER_UNIT + (in_tok or 0) / IN_TOKENS_PER_UNIT)

    def record(self, model_id: str, duration: float, in_tok: float = 0.0, out_tok: float = 0.0, k: int | None = None) -> None:
        if not model_id or duration is None or duration <= 0:
            return
        x = self.normalized(duration, in_tok, out_tok)
        with self._lock:
            self._recent.setdefault(model_id, deque(maxlen=RECENT)).append(x)
            self._history.setdefault(model_id, deque(maxlen=HISTORY)).append((k or 1, x))

    def inflation(self, model_id: str) -> float | None:
        with self._lock:
            hist = self._history.get(model_id)
            if not hist or len(hist) < MIN_SAMPLES:
                return None
            by_k: dict[int, list] = {}
            for k, x in hist:
                by_k.setdefault(k, []).append(x)
            level = next((k for k in sorted(by_k) if len(by_k[k]) >= MIN_SAMPLES), None)
            if level is None:
                return None
            low = sorted(by_k[level])
            base = low[len(low) // 2]
            recent = sorted(self._recent[model_id])
            cur = recent[len(recent) // 2]
        return cur / base if base > 0 else None

    def reset(self) -> None:
        with self._lock:
            self._recent.clear()
            self._history.clear()
            self._inflight.clear()


_MONITOR = LoadMonitor()


def get_load_monitor() -> LoadMonitor:
    return _MONITOR
