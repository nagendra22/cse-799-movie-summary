"""Run independent cross-validation folds on several CPU cores.

Each held-out movie is a separate calculation, so several can run side by side in
separate processes. Nothing about a fold changes: `n_jobs=1` runs the same function in
a plain loop. Large arrays (the feature matrix) are placed in shared memory once, so
the worker processes read the same copy instead of each receiving their own.
"""
from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import shared_memory, util

import numpy as np

SHARE_BYTES = 16 * 2 ** 20     # arrays at least this large go into shared memory

_ARRAYS = {}                   # inside a worker: name -> array
_BLOCKS = []                   # inside a worker: shared-memory handles, kept open


def _detach():
    _ARRAYS.clear()
    while _BLOCKS:
        _BLOCKS.pop().close()


def _attach(specs, small):
    """Worker start-up: open the shared arrays (read-only) and keep the small ones."""
    for name, (block, shape, dtype) in specs.items():
        shm = shared_memory.SharedMemory(name=block)
        _BLOCKS.append(shm)
        a = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
        a.flags.writeable = False
        _ARRAYS[name] = a
    _ARRAYS.update(small)
    util.Finalize(None, _detach, exitpriority=10)


def _call(fn, task):
    return fn(_ARRAYS, task)


def map_folds(fn, tasks, arrays, n_jobs=1, on_result=None):
    """[fn(arrays, task) for task in tasks], on up to `n_jobs` processes.

    Results come back in the order of `tasks` whatever order the folds finish in.
    `fn` must be a module-level function and must not modify `arrays`.
    `on_result(index, result)` is called in this process as each fold finishes.
    """
    tasks = list(tasks)
    n_jobs = max(1, min(int(n_jobs), len(tasks)))
    results = [None] * len(tasks)
    if n_jobs == 1:
        for i, task in enumerate(tasks):
            results[i] = fn(arrays, task)
            if on_result:
                on_result(i, results[i])
        return results
    blocks, specs, small = [], {}, {}
    try:
        for name, a in arrays.items():
            if isinstance(a, np.ndarray) and a.dtype.kind in "fiub" and a.nbytes >= SHARE_BYTES:
                shm = shared_memory.SharedMemory(create=True, size=a.nbytes)
                blocks.append(shm)
                np.ndarray(a.shape, dtype=a.dtype, buffer=shm.buf)[...] = a
                specs[name] = (shm.name, a.shape, a.dtype.str)
            else:
                small[name] = a
        with ProcessPoolExecutor(n_jobs, mp_context=mp.get_context("spawn"),
                                 initializer=_attach, initargs=(specs, small)) as pool:
            futures = {pool.submit(_call, fn, task): i for i, task in enumerate(tasks)}
            for fut in as_completed(futures):
                i = futures[fut]
                results[i] = fut.result()
                if on_result:
                    on_result(i, results[i])
    finally:
        for shm in blocks:
            shm.close()
            shm.unlink()
    return results
