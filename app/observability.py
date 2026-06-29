"""Lightweight structured logging + timing helpers.

In production, wire `trace()` into Langfuse/LangSmith. Here it stays dependency-free
so the scaffold runs anywhere, while giving you a single seam to instrument later.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("biolitmate")


@contextmanager
def trace(name: str, **attrs: object) -> Iterator[dict]:
    """Time a block and log it. Returns a mutable span dict you can annotate.

    Example:
        with trace("retrieve", k=4) as span:
            span["hits"] = len(results)
    """
    span: dict[str, object] = {"name": name, **attrs}
    start = time.perf_counter()
    try:
        yield span
    finally:
        span["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
        logger.info("span=%s %s", name, span)
