"""Compiled parts of training: playing many games in step and describing positions.

Keep every compiled training function in this one file. The compile cache is refreshed when
a function's own file or the game's rules change, but not when another file in train/ does.
"""
from collections import namedtuple

import numpy as np
from numba import prange

from board import DISTANCE, NEIGHBOUR_COUNT, NEIGHBOURS, START_STATIONS, STATIONS
from bots.common import closest_officer, coverage, possible_places
from bots.core import _places_after, _safest_next, choose
from engine.core import (BLACK, FUGITIVE, FUGITIVE_TICKETS, FUGITIVE_WINS, LAST_SEEN,
                         LAST_SEEN_ROUND, LOG, MAX_LEGAL, MID_DOUBLE, OFFICERS, ONGOING,
                         POLICE_TICKETS, POS, POSSIBLE, REVEAL_ROUNDS, ROUND, ROUNDS, TURN, WINNER,
                         apply, deal, legal)
from engine.jit import njit
from engine.rng import seeded, uniform

STATION_INPUTS = 7   # the mover, officers 1 to 5, the last sighting
NUMBERS = 57         # tickets, clock, distances, and the last five tickets shown
FEATURES = 31        # facts about each possible move
REMEMBERED = 5

_STARTS = np.array(START_STATIONS)
_NEXT_REVEAL = np.zeros(ROUNDS + 1, dtype=np.int64)  # moves until the next reveal
for _r in range(ROUNDS):
    _NEXT_REVEAL[_r] = min(r for r in REVEAL_ROUNDS if r > _r) - _r

# Positions side by side. Moves for position i are rows starts[i] to starts[i + 1].
View = namedtuple("View", "stations possible likely numbers starts actions features")


@njit
def likelihood(s):
    """How likely the fugitive is to be at each station, from public information alone.

    Starts from the last sighting (or the starting stations) and follows each ticket shown
    since, taking every matching route as equally likely. Places the police have ruled out
    then drop to zero.
    """
    chance = np.zeros(STATIONS + 1, dtype=np.float64)
    if s[LAST_SEEN]:
        chance[s[LAST_SEEN]] = 1.0
    else:
        for station in _STARTS:
            chance[station] = 1.0
    for r in range(s[LAST_SEEN_ROUND], s[ROUND]):
        ticket = s[LOG + r]
        first_t, last_t = (0, 3) if ticket == BLACK else (ticket, ticket)
        following = np.zeros(STATIONS + 1, dtype=np.float64)
        for station in range(1, STATIONS + 1):
            if chance[station] > 0:
                routes = 0
                for t in range(first_t, last_t + 1):
                    routes += NEIGHBOUR_COUNT[station, t]
                for t in range(first_t, last_t + 1):
                    for k in range(NEIGHBOUR_COUNT[station, t]):
                        following[NEIGHBOURS[station, t, k]] += chance[station] / routes
        chance = following
    total = 0.0
    for station in range(STATIONS + 1):
        chance[station] = chance[station] if s[POSSIBLE + station] else 0.0
        total += chance[station]
    if total <= 0:  # only for positions set up by hand, whose log does not explain them
        for station in range(STATIONS + 1):
            chance[station] = s[POSSIBLE + station]
        total = chance.sum()
    return chance / total


@njit
def _numbers(s, out):
    out[:] = 0.0
    for i in range(5):
        out[i] = s[FUGITIVE_TICKETS + i] / 10
    for i in range(OFFICERS * 3):
        out[5 + i] = s[POLICE_TICKETS + i] / 10
    count = 0
    for station in range(1, STATIONS + 1):
        count += s[POSSIBLE + station]
    out[20] = s[ROUND] / ROUNDS
    out[21] = _NEXT_REVEAL[min(s[ROUND], ROUNDS)] / 6
    out[22] = s[MID_DOUBLE]
    out[23] = np.log(count) / 5
    out[24] = (s[ROUND] - s[LAST_SEEN_ROUND]) / 6
    here = s[POS + s[TURN]]
    for i in range(OFFICERS):
        out[25 + i] = DISTANCE[s[POS + i + 1], here] / 8
    out[30] = s[TURN] / OFFICERS
    out[31] = s[LAST_SEEN] > 0
    for back in range(min(REMEMBERED, s[ROUND])):
        r = s[ROUND] - 1 - back
        out[32 + back * 5 + s[LOG + r]] = 1.0
        out[36 + back * 5] = r >= s[LAST_SEEN_ROUND]  # played since the last sighting


@njit
def _fugitive_features(s, actions, n, out):
    hides = np.zeros(4)
    for t in range(4):
        if s[FUGITIVE_TICKETS + t] > 0:
            hides[t] = np.log(1 + _places_after(s, t)) / 5
    if _NEXT_REVEAL[s[ROUND]] == 1:
        hides[:] = 0.0
    for i in range(n):
        ticket = (actions[i] % 8) // 2
        out[i, 14 + ticket] = 1.0
        out[i, 18] = actions[i] % 2
        out[i, 19] = hides[ticket]
        out[i, 20] = _safest_next(s, actions[i] // 8 + 1) / 8


@njit
def _officer_features(s, actions, n, out):
    places = np.empty(STATIONS, dtype=np.int16)
    count = possible_places(s, places)
    cover = np.empty(n, dtype=np.float64)
    coverage(s, actions, n, cover)
    for i in range(n):
        station, ticket = actions[i] // 8 + 1, (actions[i] % 8) // 2
        nearest, total, within = 99, 0, 0
        for k in range(count):
            distance = DISTANCE[station, places[k]]
            nearest = min(nearest, distance)
            total += distance
            within += distance <= 1
        out[i, 14 + ticket] = 1.0
        out[i, 18] = s[POSSIBLE + station]
        out[i, 19] = nearest / 8
        out[i, 20] = total / count / 8
        out[i, 21] = within / count
        out[i, 22] = cover[i] / 8
        out[i, 23] = cover[i] - cover[:n].max()
        out[i, 24] = s[POLICE_TICKETS + (s[TURN] - 1) * 3 + ticket] / 10
        out[i, 25] = 1.0 / count


@njit
def _features(s, chance, actions, n, out):
    """Describe each move. The first 14 columns mean the same for both sides."""
    out[:n] = 0.0
    if actions[0] == STATIONS * 8:  # a pass is the only choice, so there is nothing to compare
        return
    for i in range(n):
        station = actions[i] // 8 + 1
        for officer in range(OFFICERS):
            distance = DISTANCE[s[POS + officer + 1], station]
            out[i, officer] = distance / 8
            out[i, 5] += distance <= 1
            out[i, 6] += distance <= 2
        closest = closest_officer(s, station)
        out[i, 7], out[i, 8], out[i, 9] = closest <= 1, closest == 2, closest / 8
        for t in range(4):
            out[i, 10 + t] = NEIGHBOUR_COUNT[station, t] / 6
    if s[TURN] == FUGITIVE:
        _fugitive_features(s, actions, n, out)
    else:
        _officer_features(s, actions, n, out)
    for i in range(n):
        station = actions[i] // 8 + 1
        expected = within = close = 0.0
        for place in range(1, STATIONS + 1):
            if chance[place] > 0:
                distance = DISTANCE[station, place]
                expected += chance[place] * distance
                within += chance[place] * (distance <= 1)
                close += chance[place] * (distance <= 2)
        out[i, 26], out[i, 27] = chance[station], expected / 8
        out[i, 28], out[i, 29] = within, close
        gap = 0.0  # what the whole team would still leave uncovered
        for place in range(1, STATIONS + 1):
            if chance[place] > 0:
                nearest = DISTANCE[station, place]
                for officer in range(1, OFFICERS + 1):
                    if officer != s[TURN]:
                        nearest = min(nearest, DISTANCE[s[POS + officer], place])
                gap += chance[place] * nearest
        out[i, 30] = gap / 8


@njit(parallel=True)
def _observe(states):
    n = len(states)
    stations = np.empty((n, STATION_INPUTS), dtype=np.int64)
    possible = np.empty((n, STATIONS), dtype=np.float32)
    likely = np.empty((n, STATIONS), dtype=np.float32)
    numbers = np.empty((n, NUMBERS), dtype=np.float32)
    starts = np.zeros(n + 1, dtype=np.int64)
    found = np.empty((n, MAX_LEGAL), dtype=np.int16)
    for i in prange(n):
        starts[i + 1] = legal(states[i], found[i])
    for i in range(n):
        starts[i + 1] += starts[i]
    actions = np.empty(starts[n], dtype=np.int16)
    features = np.empty((starts[n], FEATURES), dtype=np.float32)
    for i in prange(n):
        s = states[i]
        stations[i, 0] = s[POS + s[TURN]]
        for officer in range(1, OFFICERS + 1):
            stations[i, officer] = s[POS + officer]
        stations[i, 6] = s[LAST_SEEN]
        possible[i] = s[POSSIBLE + 1:POSSIBLE + STATIONS + 1]
        chance = likelihood(s)
        likely[i] = chance[1:]
        _numbers(s, numbers[i])
        a, b = starts[i], starts[i + 1]
        actions[a:b] = found[i, :b - a]
        _features(s, chance, actions[a:b], b - a, features[a:b])
    return stations, possible, likely, numbers, starts, actions, features


def observe(states):
    """What the player to move in each game may know, and the moves they can make."""
    return View(*_observe(states))


@njit(parallel=True)
def sample(logits, starts, rngs):
    """Pick a row for each position at random by its probability. Gives rows and log chances."""
    n = len(starts) - 1
    picks = np.empty(n, dtype=np.int64)
    chance = np.empty(n, dtype=np.float32)
    for i in prange(n):
        a, b = starts[i], starts[i + 1]
        weights = np.exp((logits[a:b] - logits[a:b].max()).astype(np.float64))
        total = weights.sum()
        left = uniform(rngs[i]) * total
        pick = b - a - 1
        for k in range(b - a):
            left -= weights[k]
            if left < 0:
                pick = k
                break
        picks[i] = a + pick
        chance[i] = np.log(weights[pick] / total)
    return picks, chance


@njit
def _new_team(r, cumulative):
    return min(np.searchsorted(cumulative, uniform(r) * cumulative[-1], side="right"),
               len(cumulative) - 1)


@njit(parallel=True)
def begin(seeds, cumulative):
    n = len(seeds)
    first = deal(seeded(0, 0))
    states = np.empty((n, len(first)), dtype=np.int16)
    rngs = np.empty((n, 1), dtype=np.uint64)
    team = np.empty(n, dtype=np.int64)
    for i in prange(n):
        states[i] = deal(seeded(seeds[i], 0))
        rngs[i] = seeded(seeds[i], 1)
        team[i] = _new_team(seeded(seeds[i], 2), cumulative)
    return states, rngs, team


@njit(parallel=True)
def apply_all(states, rows, actions):
    """Play one action in each of the games `rows`."""
    for k in prange(len(rows)):
        apply(states[rows[k]], actions[k])


@njit(parallel=True)
def run_bots(states, rngs, team, teams):
    """Let ordinary police bots move. True where a network officer is now to move."""
    waiting = np.zeros(len(states), dtype=np.bool_)
    for i in prange(len(states)):
        s = states[i]
        while s[WINNER] == ONGOING and s[TURN] != FUGITIVE:
            bot = teams[team[i], s[TURN] - 1]
            if bot < 0:  # played by a network
                waiting[i] = True
                break
            apply(s, choose(s, bot, rngs[i]))
    return waiting


@njit(parallel=True)
def run_fugitives(states, rngs, team, opponents):
    """Let ordinary fugitive bots move. True where a network fugitive is to move."""
    waiting = np.zeros(len(states), dtype=np.bool_)
    for i in prange(len(states)):
        s = states[i]
        while s[WINNER] == ONGOING and s[TURN] == FUGITIVE:
            if opponents[team[i]] < 0:  # played by a network
                waiting[i] = True
                break
            apply(s, choose(s, opponents[team[i]], rngs[i]))
    return waiting


@njit(parallel=True)
def finish(states, rngs, team, seeds, cumulative, stride):
    """Score finished games and replace them with new ones, seeded `stride` later."""
    n = len(states)
    reward = np.zeros(n, dtype=np.float32)
    done = np.zeros(n, dtype=np.int8)
    played = team.copy()
    for i in prange(n):
        s = states[i]
        if s[WINNER] != ONGOING:
            reward[i] = 1.0 if s[WINNER] == FUGITIVE_WINS else -1.0
            done[i] = 1
            seeds[i] += stride
            states[i] = deal(seeded(seeds[i], 0))
            rngs[i] = seeded(seeds[i], 1)
            team[i] = _new_team(seeded(seeds[i], 2), cumulative)
    return reward, done, played


@njit
def advantages(reward, done, value, last_value, trace):
    """Generalised advantage estimates, with no discount: only the result matters."""
    steps, n = reward.shape
    out = np.empty((steps, n), dtype=np.float32)
    for i in range(n):
        following, carry = last_value[i], 0.0
        for t in range(steps - 1, -1, -1):
            running = 1 - done[t, i]
            error = reward[t, i] + following * running - value[t, i]
            carry = error + trace * running * carry
            out[t, i] = carry
            following = value[t, i]
    return out
