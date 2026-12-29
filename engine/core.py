"""Compiled game rules. The state is one flat int16 array, so copying it is cheap.

These functions trust their input; engine.game.play() is the checked version.
"""
import numpy as np
from numba import njit

from board import NEIGHBOUR_COUNT, NEIGHBOURS, START_STATIONS, STATIONS

# Tickets. The first three share their numbers with the transports in `board`.
TAXI, BUS, UNDERGROUND, BLACK, DOUBLE = range(5)
BOAT = 3  # transport number; only a black ticket pays for it

OFFICERS = 5
FUGITIVE = 0  # turn number; officers are 1 to 5
ROUNDS = 24
REVEAL_ROUNDS = (3, 8, 13, 18, 24)
ONGOING, FUGITIVE_WINS, POLICE_WIN = range(3)

# Where each value lives in the state array.
POS = 0                                     # 6: fugitive, then officers 1 to 5
FUGITIVE_TICKETS = 6                        # 5: taxi, bus, underground, black, double
POLICE_TICKETS = 11                         # 5 x 3: taxi, bus, underground
ROUND = 26                                  # moves the fugitive has made
TURN = 27
MID_DOUBLE = 28                             # 1 while the second half is owed
WINNER = 29
LAST_SEEN = 30                              # station, 0 if never seen
LAST_SEEN_ROUND = 31
LOG = 32                                    # 24: ticket shown each round
LOG_DOUBLE = LOG + ROUNDS                   # 24: 1 if it began a double move
POSSIBLE = LOG_DOUBLE + ROUNDS              # 200: 1 if the fugitive could be there
STATE_SIZE = POSSIBLE + STATIONS + 1

# An action packs (station, ticket, starts a double move) into one number.
PASS = STATIONS * 8
ACTIONS = STATIONS * 8 + 1
MAX_LEGAL = 128

_IS_REVEAL = np.zeros(ROUNDS + 1, dtype=np.bool_)
_IS_REVEAL[list(REVEAL_ROUNDS)] = True
_STARTS = np.array(START_STATIONS, dtype=np.int16)


@njit(cache=True)
def encode(station, ticket, double):
    return (station - 1) * 8 + ticket * 2 + double


@njit(cache=True)
def _officer_on(s, station):
    for i in range(1, OFFICERS + 1):
        if s[POS + i] == station:
            return True
    return False


@njit(cache=True)
def _has_second_move(s, station, first_ticket):
    """Could the fugitive move on from `station` after paying `first_ticket`?"""
    for t in range(4):
        black_left = s[FUGITIVE_TICKETS + BLACK] - (first_ticket == BLACK)
        same_left = s[FUGITIVE_TICKETS + t] - (first_ticket == t) if t != BOAT else 0
        if black_left <= 0 and same_left <= 0:
            continue
        for k in range(NEIGHBOUR_COUNT[station, t]):
            if not _officer_on(s, NEIGHBOURS[station, t, k]):
                return True
    return False


@njit(cache=True)
def _fugitive_actions(s, out):
    here, n = s[POS], 0
    may_double = (s[MID_DOUBLE] == 0 and s[FUGITIVE_TICKETS + DOUBLE] > 0
                  and s[ROUND] + 2 <= ROUNDS)
    for ticket in range(4):
        if s[FUGITIVE_TICKETS + ticket] <= 0:
            continue
        first_t, last_t = (0, 3) if ticket == BLACK else (ticket, ticket)
        first_out = n
        for t in range(first_t, last_t + 1):
            for k in range(NEIGHBOUR_COUNT[here, t]):
                to = NEIGHBOURS[here, t, k]
                if _officer_on(s, to):
                    continue
                single = encode(to, ticket, 0)
                repeated = False  # two transports can join the same pair of stations
                for i in range(first_out, n):
                    if out[i] == single:
                        repeated = True
                        break
                if repeated:
                    continue
                out[n] = single
                n += 1
                if may_double and _has_second_move(s, to, ticket):
                    out[n] = encode(to, ticket, 1)
                    n += 1
    return n


@njit(cache=True)
def _officer_actions(s, officer, out):
    here, n = s[POS + officer], 0
    for t in range(3):
        if s[POLICE_TICKETS + (officer - 1) * 3 + t] <= 0:
            continue
        for k in range(NEIGHBOUR_COUNT[here, t]):
            to = NEIGHBOURS[here, t, k]
            if not _officer_on(s, to):
                out[n] = encode(to, t, 0)
                n += 1
    return n


@njit(cache=True)
def legal(s, out):
    """Write the legal actions into `out` (MAX_LEGAL long) and return how many."""
    if s[WINNER] != ONGOING:
        return 0
    if s[TURN] == FUGITIVE:
        return _fugitive_actions(s, out)
    n = _officer_actions(s, s[TURN], out)
    if n == 0:
        out[0] = PASS
        n = 1
    return n


@njit(cache=True)
def _spread_possible(s, ticket):
    """Update where the fugitive could be after showing `ticket`."""
    reached = np.zeros(STATIONS + 1, dtype=np.int16)
    first_t, last_t = (0, 3) if ticket == BLACK else (ticket, ticket)
    for station in range(1, STATIONS + 1):
        if s[POSSIBLE + station]:
            for t in range(first_t, last_t + 1):
                for k in range(NEIGHBOUR_COUNT[station, t]):
                    reached[NEIGHBOURS[station, t, k]] = 1
    for i in range(1, OFFICERS + 1):
        reached[s[POS + i]] = 0
    s[POSSIBLE:POSSIBLE + STATIONS + 1] = reached


@njit(cache=True)
def _only_possible(s, station):
    s[POSSIBLE:POSSIBLE + STATIONS + 1] = 0
    s[POSSIBLE + station] = 1


@njit(cache=True)
def _begin_fugitive_turn(s, scratch):
    s[TURN] = FUGITIVE
    if s[ROUND] >= ROUNDS:
        s[WINNER] = FUGITIVE_WINS
    elif _fugitive_actions(s, scratch) == 0:
        s[WINNER] = POLICE_WIN


@njit(cache=True)
def apply(s, a):
    """Play legal action `a`, changing `s` in place."""
    scratch = np.empty(MAX_LEGAL, dtype=np.int16)
    mover = s[TURN]
    station, ticket, double = a // 8 + 1, (a % 8) // 2, a % 2

    if mover == FUGITIVE:
        s[POS] = station
        s[FUGITIVE_TICKETS + ticket] -= 1
        s[FUGITIVE_TICKETS + DOUBLE] -= double
        s[LOG + s[ROUND]] = ticket
        s[LOG_DOUBLE + s[ROUND]] = double
        s[ROUND] += 1
        s[MID_DOUBLE] = double
        _spread_possible(s, ticket)
        if _IS_REVEAL[s[ROUND]]:
            _only_possible(s, station)
            s[LAST_SEEN] = station
            s[LAST_SEEN_ROUND] = s[ROUND]
        if not double:
            s[TURN] = 1
            for officer in range(1, OFFICERS + 1):
                if _officer_actions(s, officer, scratch) > 0:
                    return
            s[WINNER] = FUGITIVE_WINS
        return

    if a != PASS:
        s[POS + mover] = station
        s[POLICE_TICKETS + (mover - 1) * 3 + ticket] -= 1
        s[FUGITIVE_TICKETS + ticket] += 1
        if station == s[POS]:
            _only_possible(s, station)
            s[WINNER] = POLICE_WIN
            return
        s[POSSIBLE + station] = 0
    if mover < OFFICERS:
        s[TURN] = mover + 1
    else:
        _begin_fugitive_turn(s, scratch)


@njit(cache=True)
def deal(rng):
    """A fresh game, using a numpy Generator for the starting stations."""
    s = np.zeros(STATE_SIZE, dtype=np.int16)
    starts = _STARTS.copy()
    for i in range(OFFICERS + 1):
        j = rng.integers(i, len(starts))
        starts[i], starts[j] = starts[j], starts[i]
        s[POS + i] = starts[i]
    for i, count in enumerate((4, 3, 3, 5, 2)):
        s[FUGITIVE_TICKETS + i] = count
    for officer in range(OFFICERS):
        for t, count in enumerate((10, 8, 4)):
            s[POLICE_TICKETS + officer * 3 + t] = count
    for station in _STARTS:
        s[POSSIBLE + station] = 1
    for i in range(1, OFFICERS + 1):
        s[POSSIBLE + s[POS + i]] = 0
    _begin_fugitive_turn(s, np.empty(MAX_LEGAL, dtype=np.int16))
    return s
