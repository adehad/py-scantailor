"""How many threads OpenBLAS, the matrix library inside NumPy, starts."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

BLAS_THREADS_VARIABLE: Final = "OPENBLAS_NUM_THREADS"


@contextmanager
def one_blas_thread() -> Iterator[None]:
    """Load NumPy inside this to give OpenBLAS one thread instead of one per CPU.

    The program does no matrix work worth more threads, and each one takes
    memory and spins for a while after starting. OpenBLAS reads the variable
    when NumPy loads. It is removed afterwards, so programs started from this
    one do not inherit it. A count the user has set stays.
    """
    if BLAS_THREADS_VARIABLE in os.environ:
        yield
        return
    os.environ[BLAS_THREADS_VARIABLE] = "1"
    try:
        yield
    finally:
        os.environ.pop(BLAS_THREADS_VARIABLE, None)
