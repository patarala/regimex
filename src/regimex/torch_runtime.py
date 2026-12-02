"""Set the CPU thread count required by a model's registered runtime."""

import ctypes
import os
from functools import cache

import torch

from regimex.resource_limits import ThreadBudgetExceeded, require_thread_budget


@cache
def _openmp_runtime() -> ctypes.CDLL | None:
    # On ELF systems the extension exposes the OpenMP library it actually loaded.
    # Its startup settings can outlive changes to os.environ in a notebook or service.
    try:
        library = ctypes.CDLL(torch._C.__file__)
        for query in (library.omp_get_thread_limit, library.omp_get_dynamic):
            query.argtypes = ()
            query.restype = ctypes.c_int
    except AttributeError, OSError:
        return None
    return library


def configure_torch_threads(threads: int) -> None:
    require_thread_budget(threads)
    if threads > 1 and torch.backends.openmp.is_available():  # type: ignore[no-untyped-call]
        runtime = _openmp_runtime()
        if runtime is not None and (limit := runtime.omp_get_thread_limit()) < threads:
            raise ThreadBudgetExceeded(
                f"Requested {threads} CPU threads but the active OpenMP runtime permits {limit}."
            )
        dynamic = os.environ.get("OMP_DYNAMIC", "false").strip().lower()
        if dynamic != "false" or (runtime is not None and runtime.omp_get_dynamic()):
            # Some CPU kernels return incorrect values when OpenMP shrinks their team.
            raise ThreadBudgetExceeded(
                "A multi-thread PyTorch run requires OMP_DYNAMIC=FALSE. "
                "Restart with fixed OpenMP teams or request one CPU thread."
            )
    torch.set_num_threads(threads)
