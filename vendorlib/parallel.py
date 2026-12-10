"""Bounded process-pool map (forkserver context, so CUDA/threads in the parent are never forked)."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Callable, Iterable, Iterator


def parallel_map(func: Callable, tasks: Iterable, workers: int,
                 initializer: Callable | None = None, initargs: tuple = (),
                 max_inflight: int | None = None) -> Iterator:
    """Yield func(task) results in completion order, keeping at most max_inflight tasks queued.

    The bound keeps memory flat when tasks are large (e.g. 32 MB SDF blocks).
    """
    max_inflight = max_inflight or 2 * workers
    ctx = mp.get_context("forkserver")
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                             initializer=initializer, initargs=initargs)
    pending: set = set()
    try:
        for task in tasks:
            pending.add(ex.submit(func, task))
            if len(pending) >= max_inflight:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    yield fut.result()
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                yield fut.result()
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        for proc in list((getattr(ex, "_processes", None) or {}).values()):
            proc.terminate()
        raise
    ex.shutdown(wait=True)
