"""The station network: which stations connect, and by which transport."""
from pathlib import Path

import numpy as np

STATIONS = 199
TAXI, BUS, UNDERGROUND, BOAT = range(4)
TRANSPORT_NAMES = ("taxi", "bus", "underground", "boat")

START_STATIONS = (13, 26, 34, 50, 53, 62, 91, 94, 103,
                  112, 117, 132, 138, 141, 155, 174, 197, 198)


def _load_connections():
    links = []
    text = Path(__file__).with_name("connections.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line and not line.startswith("#"):
            a, b, transport = line.split()
            links.append((int(a), int(b), TRANSPORT_NAMES.index(transport)))
    return tuple(links)


CONNECTIONS = _load_connections()


def _load_positions():
    text = Path(__file__).with_name("layout.txt").read_text(encoding="utf-8")
    rows = (map(int, line.split()) for line in text.splitlines() if not line.startswith("#"))
    return {station: (x, y) for station, x, y in rows}


MAP_WIDTH, MAP_HEIGHT = 1600, 1200
MAP_POSITIONS = _load_positions()


def _build_tables():
    lists = [[[] for _ in TRANSPORT_NAMES] for _ in range(STATIONS + 1)]
    for a, b, t in CONNECTIONS:
        lists[a][t].append(b)
        lists[b][t].append(a)
    widest = max(len(links) for station in lists for links in station)
    counts = np.zeros((STATIONS + 1, len(TRANSPORT_NAMES)), dtype=np.int16)
    table = np.zeros((STATIONS + 1, len(TRANSPORT_NAMES), widest), dtype=np.int16)
    for s, station in enumerate(lists):
        for t, links in enumerate(station):
            counts[s, t] = len(links)
            table[s, t, :len(links)] = sorted(links)
    return table, counts


# NEIGHBOURS[station, transport, :NEIGHBOUR_COUNT[station, transport]]
NEIGHBOURS, NEIGHBOUR_COUNT = _build_tables()


def neighbours(station, transport):
    """Stations one move away from `station` by `transport`, in number order."""
    return NEIGHBOURS[station, transport, :NEIGHBOUR_COUNT[station, transport]].tolist()


def _measure_distances():
    """Moves between every pair of stations for an officer (no boats)."""
    links = [{n for t in (TAXI, BUS, UNDERGROUND) for n in neighbours(s, t)}
             for s in range(STATIONS + 1)]
    distance = np.zeros((STATIONS + 1, STATIONS + 1), dtype=np.int8)
    for start in range(1, STATIONS + 1):
        reached, edge, steps = {start}, {start}, 0
        while edge:
            distance[start, list(edge)] = steps
            edge = {n for s in edge for n in links[s]} - reached
            reached |= edge
            steps += 1
    return distance


DISTANCE = _measure_distances()
