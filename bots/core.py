"""Compiled strategies. Each scores the legal actions and the best score wins.

Ties are broken at random, so bots do not repeat themselves. Police strategies run with
the fugitive's station blanked out; they work from POSSIBLE, which is public.
"""
import numpy as np

from board import DISTANCE, NEIGHBOUR_COUNT, NEIGHBOURS, STATIONS, UNDERGROUND
from engine.core import (BLACK, FUGITIVE, FUGITIVE_TICKETS, MAX_LEGAL, OFFICERS, POS, POSSIBLE,
                         REVEAL_ROUNDS, ROUND, ROUNDS, TURN, legal)
from engine.jit import njit
from engine.rng import below, uniform

RANDOM, CHASER, NET, BLOCKER, RUNNER, GHOST = range(6)

_IS_REVEAL = np.zeros(ROUNDS + 2, dtype=np.bool_)
_IS_REVEAL[list(REVEAL_ROUNDS)] = True
_TIE = 1e-6        # random nudge, smaller than any real difference in score
_UNSAFE = -1000.0  # an officer could reach this station next turn


# --- police --------------------------------------------------------------

@njit
def _possible_places(s, out):
    n = 0
    for station in range(1, STATIONS + 1):
        if s[POSSIBLE + station]:
            out[n] = station
            n += 1
    return n


@njit
def _chaser(s, actions, n, r):
    """Guess one place the fugitive could be and head straight for it."""
    places = np.empty(STATIONS, dtype=np.int16)
    target = places[below(r, _possible_places(s, places))]
    best, best_score = 0, -np.inf
    for i in range(n):
        score = -DISTANCE[actions[i] // 8 + 1, target] + _TIE * uniform(r)
        if score > best_score:
            best, best_score = i, score
    return actions[best]


@njit
def _net(s, actions, n, r):
    """Get as close as possible to every place the fugitive could be."""
    places = np.empty(STATIONS, dtype=np.int16)
    count = _possible_places(s, places)
    best, best_score = 0, -np.inf
    for i in range(n):
        total = 0
        for k in range(count):
            total += DISTANCE[actions[i] // 8 + 1, places[k]]
        score = -total + _TIE * uniform(r)
        if score > best_score:
            best, best_score = i, score
    return actions[best]


@njit
def _blocker(s, actions, n, r):
    """Make sure some officer is near every possible place, rather than all chasing one.

    Smaller weights keep idle officers drifting closer and favour underground stations.
    """
    places = np.empty(STATIONS, dtype=np.int16)
    count = _possible_places(s, places)
    others = np.full(STATIONS, 99, dtype=np.int16)
    for k in range(count):
        for officer in range(1, OFFICERS + 1):
            if officer != s[TURN]:
                others[k] = min(others[k], DISTANCE[s[POS + officer], places[k]])
    best, best_score = 0, -np.inf
    for i in range(n):
        station = actions[i] // 8 + 1
        gaps = own = 0
        for k in range(count):
            distance = DISTANCE[station, places[k]]
            gaps += min(others[k], distance)
            own += distance
        score = -(gaps + 0.25 * own) / count + _TIE * uniform(r)
        if NEIGHBOUR_COUNT[station, UNDERGROUND] > 0:
            score += 0.1
        if score > best_score:
            best, best_score = i, score
    return actions[best]


# --- fugitive ------------------------------------------------------------

@njit
def _closest_officer(s, station):
    closest = 99
    for officer in range(1, OFFICERS + 1):
        closest = min(closest, DISTANCE[s[POS + officer], station])
    return closest


@njit
def _safest_next(s, station):
    """Best distance from the police one more move after `station`."""
    best = 0
    for t in range(4):
        if s[FUGITIVE_TICKETS + t] <= 0 and s[FUGITIVE_TICKETS + BLACK] <= 0:
            continue
        for k in range(NEIGHBOUR_COUNT[station, t]):
            best = max(best, _closest_officer(s, NEIGHBOURS[station, t, k]))
    return best


@njit
def _all_singles_unsafe(s, actions, n):
    for i in range(n):
        if actions[i] % 2 == 0 and _closest_officer(s, actions[i] // 8 + 1) > 1:
            return False
    return True


@njit
def _places_after(s, ticket):
    """How many places the police would have to consider after seeing `ticket`."""
    reached = np.zeros(STATIONS + 1, dtype=np.bool_)
    first_t, last_t = (0, 3) if ticket == BLACK else (ticket, ticket)
    for station in range(1, STATIONS + 1):
        if s[POSSIBLE + station]:
            for t in range(first_t, last_t + 1):
                for k in range(NEIGHBOUR_COUNT[station, t]):
                    reached[NEIGHBOURS[station, t, k]] = True
    for officer in range(1, OFFICERS + 1):
        reached[s[POS + officer]] = False
    return reached.sum()


@njit
def _evade(s, actions, n, r, hide):
    """Shared by runner (hide=False) and ghost (hide=True).

    Both start a double move only when every single move could be caught, and then aim for
    the safest second stop. Runner maximises distance from the closest officer. Ghost only
    insists on being out of reach, then keeps the police guessing.
    """
    emergency = _all_singles_unsafe(s, actions, n)
    next_round = s[ROUND] + 1
    places = np.zeros(4, dtype=np.float64)
    if hide:
        for ticket in range(4):
            if s[FUGITIVE_TICKETS + ticket] > 0:
                places[ticket] = 1.0 if _IS_REVEAL[next_round] else _places_after(s, ticket)
        plain = max(places[0], places[1], places[2])
    best, best_score = 0, -np.inf
    for i in range(n):
        station, ticket, double = actions[i] // 8 + 1, (actions[i] % 8) // 2, actions[i] % 2
        if double and not emergency:
            continue
        distance = _safest_next(s, station) if double else _closest_officer(s, station)
        score = float(distance)
        if hide:
            score = places[ticket] + 0.5 * min(distance, 4)
        if distance <= 1:
            score += _UNSAFE
        if ticket == BLACK:
            # Worth a scarce ticket only if it hides much more than an ordinary one.
            worthwhile = hide and next_round > 2 and places[BLACK] >= 1.5 * plain
            if not worthwhile:
                score -= 100.0
        score += _TIE * uniform(r)
        if score > best_score:
            best, best_score = i, score
    return actions[best]


# --- choosing ------------------------------------------------------------

@njit
def choose(s, bot, r):
    """The action strategy number `bot` picks for whoever's turn it is."""
    actions = np.empty(MAX_LEGAL, dtype=np.int16)
    n = legal(s, actions)
    if n == 1:
        return actions[0]
    if bot == RANDOM:
        return actions[below(r, n)]
    if s[TURN] == FUGITIVE:
        return _evade(s, actions, n, r, bot == GHOST)
    hidden, s[POS] = s[POS], 0
    if bot == CHASER:
        chosen = _chaser(s, actions, n, r)
    elif bot == NET:
        chosen = _net(s, actions, n, r)
    else:
        chosen = _blocker(s, actions, n, r)
    s[POS] = hidden
    return chosen
