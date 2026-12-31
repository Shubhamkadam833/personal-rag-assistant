"""
cache.py — small in-memory caches with a size limit and an expiry time.

Used for question embeddings (rag/embeddings.py) and Public-only search
results (rag/retriever.py). Nothing is written to disk, nothing leaves the
process, and everything is gone when the app restarts.

  hit       the result was already stored and is still valid, so it's reused
  miss      it wasn't (or had expired), so the work is done and stored
  TTL       how long an entry stays valid
  eviction  when full, the entry used least recently is dropped

A cache must never break the app: callers treat any error here as a miss.
"""

import sys
import threading
import time
from collections import OrderedDict
from copy import deepcopy


class TTLCache:
    def __init__(self, name: str, max_entries: int, ttl_s: float):
        self.name, self.max_entries, self.ttl_s = name, max_entries, ttl_s
        self._data: OrderedDict = OrderedDict()   # key -> (expires_at, value)
        self._lock = threading.Lock()
        self.hits = self.misses = self.evictions = 0

    def get(self, key):
        """The stored value, or None on a miss. Returns a copy, so callers can't change what's stored."""
        now = time.monotonic()
        with self._lock:
            entry = self._data.get(key)
            if entry is None or entry[0] <= now:
                if entry is not None:
                    del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return deepcopy(entry[1])

    def put(self, key, value) -> None:
        with self._lock:
            self._data[key] = (time.monotonic() + self.ttl_s, deepcopy(value))
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def stats(self) -> dict:
        """Counts and sizes only: never keys or values, which can hold question text."""
        with self._lock:
            total = self.hits + self.misses
            return {"name": self.name, "entries": len(self._data), "max_entries": self.max_entries,
                    "ttl_s": self.ttl_s, "hits": self.hits, "misses": self.misses,
                    "hit_rate": round(self.hits / total, 3) if total else None,
                    "evictions": self.evictions, "approx_bytes": _approx_bytes(self._data)}


def _approx_bytes(obj, seen=None) -> int:
    """Rough deep size. shortcut: ignores shared objects' exact layout; fine for a diagnostics panel."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(_approx_bytes(k, seen) + _approx_bytes(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set, frozenset)):
        size += sum(_approx_bytes(x, seen) for x in obj)
    return size
