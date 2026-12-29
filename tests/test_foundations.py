"""Random numbers, travel distances and the compile cache."""
import shutil
from collections import Counter

from board import CONNECTIONS, BOAT, DISTANCE
from engine.jit import ROOT, source_digest
from engine.rng import below, seeded, uniform


def test_same_seed_same_numbers():
    a, b, c = seeded(1), seeded(1), seeded(2)
    first = [below(a, 1000) for _ in range(20)]
    assert first == [below(b, 1000) for _ in range(20)]
    assert first != [below(c, 1000) for _ in range(20)]


def test_below_is_even_and_in_range():
    r = seeded(3)
    counts = Counter(below(r, 6) for _ in range(60_000))
    assert set(counts) == set(range(6))
    assert all(9_500 < n < 10_500 for n in counts.values())


def test_uniform_is_between_zero_and_one():
    r = seeded(4)
    values = [uniform(r) for _ in range(10_000)]
    assert 0 <= min(values) and max(values) < 1
    assert 0.48 < sum(values) / len(values) < 0.52


def test_police_distances():
    assert DISTANCE[1, 1] == 0
    assert DISTANCE[1, 46] == 1
    assert DISTANCE[2, 1] == 3                    # 2-20-9-1
    assert (DISTANCE == DISTANCE.T).all()
    for a, b, transport in CONNECTIONS:
        if transport == BOAT:
            assert DISTANCE[a, b] > 1             # officers have no boats
        else:
            assert DISTANCE[a, b] == 1
            assert (abs(DISTANCE[a] - DISTANCE[b]) <= 1)[1:].all()


def test_editing_the_rules_or_board_retires_old_compiled_code(tmp_path):
    for name in ("board", "engine", "bots", "sim"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__"))
    before = source_digest(tmp_path)
    assert before == source_digest(tmp_path)
    for edited in ("engine/core.py", "board/connections.txt"):
        path = tmp_path / edited
        path.write_text(path.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
        after = source_digest(tmp_path)
        assert after != before
        before = after
