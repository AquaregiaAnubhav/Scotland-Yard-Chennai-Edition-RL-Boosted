"""The board must match the connection list agreed in plan.md (A1)."""
import math
from collections import Counter

from board import (BOAT, BUS, CONNECTIONS, MAP_POSITIONS, ROUTES, START_STATIONS, TAXI,
                   TRANSPORT_NAMES, UNDERGROUND, neighbours)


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


def test_every_station_has_a_place_on_the_map():
    assert set(MAP_POSITIONS) == set(range(1, 200))
    assert all(40 <= x <= 1560 and 40 <= y <= 1160 for x, y in MAP_POSITIONS.values())


def test_stations_do_not_crowd_each_other():
    spots = list(MAP_POSITIONS.values())
    closest = min(math.dist(a, b) for i, a in enumerate(spots) for b in spots[:i])
    assert closest >= 60


def test_taxi_lines_never_cross():
    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    lines = [(a, b) for a, b, t in CONNECTIONS if t == TAXI]
    for i, (a, b) in enumerate(lines):
        for c, d in lines[:i]:
            if len({a, b, c, d}) == 4:
                p, q, r, s = (MAP_POSITIONS[n] for n in (a, b, c, d))
                assert not (side(p, q, r) * side(p, q, s) < 0 and side(r, s, p) * side(r, s, q) < 0)


def test_every_connection_is_drawn_once_between_its_own_stations():
    drawn = Counter((r["a"], r["b"], r["kind"]) for r in ROUTES)
    assert drawn == Counter((a, b, TRANSPORT_NAMES[t]) for a, b, t in CONNECTIONS)
    for r in ROUTES:
        ends = sorted((r["points"][0], r["points"][-1]))
        stations = sorted(list(MAP_POSITIONS[s]) for s in (r["a"], r["b"]))
        assert all(math.dist(p, q) < 8 for p, q in zip(ends, stations)), r


def test_metro_lines_are_curves_and_buses_use_a_street_only_beside_a_taxi():
    taxis = {(r["a"], r["b"]) for r in ROUTES if r["kind"] == "taxi"}
    for r in ROUTES:
        if r["kind"] == "underground":
            assert not r["street"] and len(r["points"]) > 10
        if r["kind"] == "bus":
            assert r["street"] == ((r["a"], r["b"]) in taxis)
