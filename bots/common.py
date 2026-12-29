"""Small compiled helpers shared by the strategies."""
import numpy as np

from board import DISTANCE, NEIGHBOUR_COUNT, STATIONS, UNDERGROUND
from engine.core import OFFICERS, POS, POSSIBLE, TURN
from engine.jit import njit


@njit
def possible_places(s, out):
    """List the stations the fugitive could be on and return how many."""
    n = 0
    for station in range(1, STATIONS + 1):
        if s[POSSIBLE + station]:
            out[n] = station
            n += 1
    return n


@njit
def closest_officer(s, station):
    """Moves the nearest officer needs to reach `station`, ignoring tickets."""
    closest = 99
    for officer in range(1, OFFICERS + 1):
        closest = min(closest, DISTANCE[s[POS + officer], station])
    return closest


@njit
def all_singles_unsafe(s, actions, n):
    """True if an officer could reach every station the fugitive can step to."""
    for i in range(n):
        if actions[i] % 2 == 0 and closest_officer(s, actions[i] // 8 + 1) > 1:
            return False
    return True


@njit
def coverage(s, actions, n, scores):
    """Score an officer's actions by how well the team would then cover the possible places.

    Mostly the average gap between each possible place and its nearest officer. Smaller
    weights keep idle officers drifting closer and favour underground stations.
    """
    places = np.empty(STATIONS, dtype=np.int16)
    count = possible_places(s, places)
    others = np.full(STATIONS, 99, dtype=np.int16)
    for k in range(count):
        for officer in range(1, OFFICERS + 1):
            if officer != s[TURN]:
                others[k] = min(others[k], DISTANCE[s[POS + officer], places[k]])
    for i in range(n):
        station = actions[i] // 8 + 1
        gaps = own = 0
        for k in range(count):
            distance = DISTANCE[station, places[k]]
            gaps += min(others[k], distance)
            own += distance
        scores[i] = -(gaps + 0.25 * own) / count
        if NEIGHBOUR_COUNT[station, UNDERGROUND] > 0:
            scores[i] += 0.1
