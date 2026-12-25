"""The program loads NumPy with one OpenBLAS thread."""

import os
import sys
from types import ModuleType

import pytest

import scantailor.__main__
import scantailor.cli.__main__
from scantailor.core.blas_threads import BLAS_THREADS_VARIABLE


@pytest.mark.parametrize(
    ("entry_point", "program", "loads_numpy_when"),
    [
        pytest.param(scantailor.__main__, "scantailor.main", "imported", id="window"),
        pytest.param(
            scantailor.cli.__main__, "scantailor.cli.main", "run", id="command line"
        ),
    ],
)
@pytest.mark.parametrize(
    ("users_count", "count"), [(None, "1"), ("4", "4")], ids=["unset", "set by user"]
)
def test_the_program_loads_with_one_blas_thread_unless_the_user_set_a_count(
    entry_point, program, loads_numpy_when, users_count, count, monkeypatch
):
    monkeypatch.delenv(BLAS_THREADS_VARIABLE, raising=False)
    if users_count is not None:
        monkeypatch.setenv(BLAS_THREADS_VARIABLE, users_count)
    seen = {}

    def note(moment):
        seen[moment] = os.environ.get(BLAS_THREADS_VARIABLE)
        return 0

    class Program(ModuleType):
        def __getattr__(self, name):
            if name != "main":
                raise AttributeError(name)
            note("imported")
            return lambda: note("run")

    monkeypatch.setitem(sys.modules, program, Program(program))

    entry_point.main()

    assert seen[loads_numpy_when] == count
    assert os.environ.get(BLAS_THREADS_VARIABLE) == users_count
