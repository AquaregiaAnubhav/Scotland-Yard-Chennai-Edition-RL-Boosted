"""Work out how each connection is drawn on the Chennai map, and save board/routes.json.

Run: python art/routes.py (needs numpy). Taxis follow the painted streets, and boats the river.
Metro lines are always direct curves. So are bus lines, unless a taxi links the same two
stations: then the bus runs beside the taxi. Curves bend to stay clear of other stations, place
names and lines already drawn.
"""
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from board import CONNECTIONS, MAP_POSITIONS as SPOTS, TRANSPORT_NAMES  # noqa: E402

ALL = np.array([SPOTS[s] for s in range(1, 200)], float)
RIVER = [(1572, 632), (1500, 640), (1328, 632), (1130, 570), (985, 560), (905, 612), (880, 700), (930, 800),
         (926, 880), (850, 965), (700, 1010), (560, 1040), (440, 1085), (250, 1140), (-60, 1170)]
BESIDE = 4.3   # how far a bus runs from the middle of a street
# Place names on the map: lines of text, centre, width and height, in map units.
NAMES = [
    (["Anna Nagar", "Tower"], 199, 62, 116, 46), (["Chepauk", "Stadium"], 559, 173, 84, 44),
    (["Valluvar", "Kottam"], 987, 164, 94, 46), (["Madras", "High Court"], 1189, 62, 116, 46),
    (["Fort St. George"], 1512, 394, 168, 27), (["Kapaleeshwarar", "Temple"], 1176, 519, 158, 48),
    (["Chennai", "Central"], 325, 606, 84, 46), (["Thousand Lights", "Mosque"], 112, 648, 168, 46),
    (["Santhome", "Basilica"], 1341, 731, 96, 46), (["Marina", "Lighthouse"], 1488, 768, 116, 46),
    (["St. Thomas Mount"], 111, 1115, 180, 27), (["IIT Madras"], 1174, 1164, 114, 27)]


def smooth(points, step=8):
    """A Catmull-Rom curve through `points`."""
    p, out = [points[0], *points, points[-1]], []
    for i in range(1, len(p) - 2):
        a, b, c, d = map(np.array, p[i - 1:i + 3])
        for t in np.arange(0, 1, step / max(1, math.dist(b, c))):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
                             + (3 * b - a - 3 * c + d) * t**3))
    return np.array(out + [np.array(points[-1])])


def by_river(a, b):
    river, p, q = smooth(RIVER), *(np.array(SPOTS[s], float) for s in (a, b))
    i, j = sorted(np.argmin(((river - s) ** 2).sum(1)) for s in (p, q))
    if np.linalg.norm(river[i] - p) > np.linalg.norm(river[i] - q):
        p, q = q, p
    return np.vstack([p, river[i + 4:j - 3], q])


def curve(a, b, drawn):
    p, q = np.array(SPOTS[a], float), np.array(SPOTS[b], float)
    t = np.linspace(0, 1, 48)[:, None]
    across, length = np.array([-(q - p)[1], (q - p)[0]]), np.linalg.norm(q - p)
    others, best = np.delete(ALL, [a - 1, b - 1], 0), None
    for size in np.arange(.09, .42, .02):
        for bend in (size, -size):
            c = (p + q) / 2 + 2 * bend * across
            line = (1 - t) ** 2 * p + 2 * t * (1 - t) * c + t**2 * q
            dx, dy = (abs(line[:, None, i] - others[None, :, i]) for i in (0, 1))
            hits = np.clip(1 - np.maximum(dx / 27, dy / 23), 0, None).max(1)   # over a station marker
            named = sum(((abs(line[:, 0] - x) < w / 2) & (abs(line[:, 1] - y) < h / 2)).sum()
                        for _, x, y, w, h in NAMES)
            middle = line[8:-8]
            close = sum((np.sqrt(((middle[:, None] - other[None]) ** 2).sum(2)).min(1) < 7).sum()
                        for other in drawn)
            outside = ((line[:, 0] > 1480) | (line[:, 0] < 40) | (line[:, 1] < 45)).sum()
            cost = 60 * hits.sum() + 4 * named + 3.5 * close + 40 * outside + 170 * size * (length / 250) ** .5
            if best is None or cost < best[0]:
                best = cost, line, hits.max()
    return best[1], best[2]


def beside(a, b):
    p, q = (np.array(SPOTS[s], float) for s in (min(a, b), max(a, b)))
    shift = BESIDE * np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p)
    return [p + shift, q + shift]


def every_route():
    pairs = collections.defaultdict(list)
    for a, b, t in CONNECTIONS:
        pairs[TRANSPORT_NAMES[t]].append((a, b))
    taxis, out, drawn, crossing = {frozenset(e) for e in pairs["taxi"]}, [], [], []
    for kind in ("taxi", "boat", "underground", "bus"):
        for a, b in sorted(pairs[kind], key=lambda e: math.dist(SPOTS[e[0]], SPOTS[e[1]])):
            street = kind == "taxi" or (kind == "bus" and frozenset((a, b)) in taxis)
            if kind == "taxi":
                points = [SPOTS[a], SPOTS[b]]
            elif kind == "boat":
                points = by_river(a, b)
            elif street:
                points = beside(a, b)
            else:
                points, hit = curve(a, b, drawn)
                drawn.append(points)
                if hit > .3:
                    crossing.append((kind, a, b))
            out.append({"a": a, "b": b, "kind": kind, "street": street,
                        "points": [[round(float(x), 1), round(float(y), 1)] for x, y in points]})
    return out, crossing


if __name__ == "__main__":
    routes, crossing = every_route()
    (ROOT / "board" / "routes.json").write_text(
        '{"names": ' + json.dumps(NAMES) + ',\n"routes": [\n'
        + ",\n".join(json.dumps(r, separators=(",", ":")) for r in routes) + "\n]}\n", encoding="utf-8")
    print(collections.Counter((r["kind"], "street" if r["street"] else "curve") for r in routes))
    print("curves passing under another station:", crossing)
