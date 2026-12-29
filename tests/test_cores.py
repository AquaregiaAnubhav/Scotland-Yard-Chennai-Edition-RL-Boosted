"""Heavy work must stay on the performance cores."""
import subprocess
import sys

from engine.cores import FAST_CPUS, allowed_cpus, pick_fast
from engine.jit import ROOT


def test_picks_only_the_fastest_kind_of_core():
    assert pick_fast([(1, [0, 1]), (0, [2]), (0, [3]), (1, [10, 11])]) == [0, 1, 10, 11]


def test_uses_every_core_when_they_are_all_alike():
    assert pick_fast([(0, [0, 1]), (0, [2, 3])]) == [0, 1, 2, 3]


def test_this_process_is_restricted():
    assert set(allowed_cpus()) <= set(FAST_CPUS)


def test_any_program_using_the_engine_is_restricted():
    code = "import sim; from engine.cores import allowed_cpus; print(*allowed_cpus())"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    assert [int(c) for c in out.split()] == FAST_CPUS
