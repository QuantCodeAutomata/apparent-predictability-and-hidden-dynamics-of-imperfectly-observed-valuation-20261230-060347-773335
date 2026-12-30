"""Process based parallel map with reproducible random number streams."""

import multiprocessing as mp
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src import config


def rng_for(*keys: int) -> np.random.Generator:
    """Generator identified by the base seed and integer keys (experiment, cell, draw)."""
    return np.random.default_rng([config.SEED, *[int(k) for k in keys]])


def _single_thread() -> None:
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"


def parallel_map(func: Callable, tasks: Sequence[tuple], jobs: int = config.N_JOBS,
                 chunksize: int = 1) -> list:
    """``[func(*task) for task in tasks]`` in ``jobs`` processes, in task order."""
    if jobs <= 1 or len(tasks) <= 1:
        return [func(*task) for task in tasks]
    _single_thread()
    context = mp.get_context("forkserver")
    with ProcessPoolExecutor(jobs, mp_context=context) as pool:
        return list(pool.map(func, *zip(*tasks), chunksize=chunksize))
