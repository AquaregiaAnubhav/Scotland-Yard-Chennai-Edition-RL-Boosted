"""The board must match the connection list agreed in plan.md (A1)."""
from collections import Counter

from board import BOAT, BUS, CONNECTIONS, START_STATIONS, TAXI, UNDERGROUND, neighbours


def test_link_counts_per_transport():
    assert Counter(t for _, _, t in CONNECTIONS) == {TAXI: 345, BUS: 99, UNDERGROUND: 20, BOAT: 3}


def test_no_link_is_listed_twice():
    assert len({(min(a, b), max(a, b), t) for a, b, t in CONNECTIONS}) == len(CONNECTIONS)


def test_known_stations_have_the_right_neighbours():
    assert neighbours(1, TAXI) == [8, 9]
    assert neighbours(1, BUS) == [46, 58]
    assert neighbours(1, UNDERGROUND) == [46]
    assert neighbours(1, BOAT) == []
    assert neighbours(157, BOAT) == [115, 194]


def test_disputed_links_follow_the_agreed_default():
    assert 112 in neighbours(99, TAXI)
    assert 198 in neighbours(159, TAXI)
    assert 14 not in neighbours(13, TAXI)


def test_links_work_in_both_directions():
    for a, b, t in CONNECTIONS:
        assert b in neighbours(a, t)
        assert a in neighbours(b, t)


def test_every_station_can_be_reached_by_the_police():
    seen, queue = {1}, [1]
    while queue:
        here = queue.pop()
        for t in (TAXI, BUS, UNDERGROUND):
            for n in neighbours(here, t):
                if n not in seen:
                    seen.add(n)
                    queue.append(n)
    assert seen == set(range(1, 200))


def test_start_stations():
    assert len(set(START_STATIONS)) == 18
    assert all(1 <= s <= 199 for s in START_STATIONS)
