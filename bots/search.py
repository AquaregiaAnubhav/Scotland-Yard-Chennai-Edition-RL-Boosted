"""Monte Carlo tree search for either side.

Each simulation plays one possible future to the end. The searching side's moves form a
tree and are chosen by how well they have done so far (UCB); the other side plays a simple
strategy with some random moves. Past the tree, both sides play that way.

Hidden information: a police search guesses a station for the fugitive at the start of
every simulation, favouring the more likely ones. It is never told the real one. A
fugitive search knows its own station, and has the simulated officers chase a decoy: a
place they might believe it to be, which moves with each ticket shown and is corrected
whenever the fugitive is revealed.
"""
import numpy as np

from board import DISTANCE, NEIGHBOUR_COUNT, NEIGHBOURS, STATIONS
from bots.common import all_singles_unsafe, closest_officer, coverage, possible_places
from engine.core import (ACTIONS, BLACK, FUGITIVE, FUGITIVE_TICKETS, MAX_LEGAL, OFFICERS, ONGOING, PASS,
                         POLICE_TICKETS, POLICE_WIN, POS, POSSIBLE, REVEAL_ROUNDS, ROUND, ROUNDS,
                         TURN, WINNER, apply_fast, encode, legal)
from engine.jit import njit
from engine.rng import below, uniform

_IS_REVEAL = np.zeros(ROUNDS + 2, dtype=np.bool_)
_IS_REVEAL[list(REVEAL_ROUNDS)] = True

# Tuning, measured in games between bots.
EXPLORE = 0          # how readily to try moves that have done less well
POLICE_RANDOM = 1    # share of random moves by simulated officers
FUGITIVE_RANDOM = 2  # share of random moves by the simulated fugitive
TEAMWORK = 3         # credit an officer loses when a teammate makes the capture
LIKELY = 4           # 5 values: how likely the fugitive is to be 1, 2, 3, 4 or 5+ moves
#                      from the nearest officer, compared with other possible places
HINT = 9             # early push towards moves the blocker strategy likes (police only)
TUNING = np.array([0.5, 0.1, 0.1, 0.1, 0.2, 1.0, 0.6, 0.55, 0.45, 10.0])


@njit
def _officer_on(g, station):
    for i in range(1, OFFICERS + 1):
        if g[POS + i] == station:
            return True
    return False


@njit
def _random_neighbour(g, station, ticket, r):
    """A random unoccupied station reachable with `ticket`, or `station` if none is."""
    first_t, last_t = (0, 3) if ticket == BLACK else (ticket, ticket)
    chosen, seen = station, 0
    for t in range(first_t, last_t + 1):
        for k in range(NEIGHBOUR_COUNT[station, t]):
            to = NEIGHBOURS[station, t, k]
            if not _officer_on(g, to):
                seen += 1
                if below(r, seen) == 0:
                    chosen = to
    return chosen


@njit
def _simple_fugitive_move(g, randomness, r):
    """Usually the step that ends farthest from the nearest officer."""
    here, best, best_score = g[POS], -1, -1.0
    at_random = uniform(r) < randomness
    for ordinary in (True, False):  # black tickets only when nothing else works
        for t in range(3 if ordinary else 4):
            ticket = t if ordinary else BLACK
            if g[FUGITIVE_TICKETS + ticket] <= 0:
                continue
            for k in range(NEIGHBOUR_COUNT[here, t]):
                to = NEIGHBOURS[here, t, k]
                if _officer_on(g, to):
                    continue
                score = uniform(r)
                if not at_random:
                    score += closest_officer(g, to)
                if score > best_score:
                    best, best_score = encode(to, ticket, 0), score
        if best >= 0:
            break
    return best


@njit
def _simple_officer_move(g, target, randomness, r):
    """Usually the step that ends nearest to `target`."""
    officer = g[TURN]
    here, best, best_score = g[POS + officer], PASS, 1e9
    at_random = uniform(r) < randomness
    for t in range(3):
        if g[POLICE_TICKETS + (officer - 1) * 3 + t] <= 0:
            continue
        for k in range(NEIGHBOUR_COUNT[here, t]):
            to = NEIGHBOURS[here, t, k]
            if _officer_on(g, to):
                continue
            score = uniform(r)
            if not at_random:
                score += DISTANCE[to, target]
            if score < best_score:
                best, best_score = encode(to, t, 0), score
    return best


@njit
def _follow(g, a, mover, decoy, knows, r):
    """Where simulated officers believe the fugitive is, after action `a` by `mover`."""
    if knows:
        return g[POS]
    if mover == FUGITIVE:
        if _IS_REVEAL[g[ROUND]]:
            return g[POS]
        return _random_neighbour(g, decoy, (a % 8) // 2, r)
    if g[POS + mover] == decoy:  # nobody was there, so try somewhere close by
        return _random_neighbour(g, decoy, BLACK, r)
    return decoy


@njit
def _simple_step(g, decoy, knows, tuning, r):
    mover = g[TURN]
    if mover == FUGITIVE:
        a = _simple_fugitive_move(g, tuning[FUGITIVE_RANDOM], r)
    else:
        a = _simple_officer_move(g, decoy, tuning[POLICE_RANDOM], r)
    apply_fast(g, a)
    return _follow(g, a, mover, decoy, knows, r)


@njit
def playout_wins(s, games, r):
    """How many of `games` simple playouts from `s` the police win."""
    wins = 0
    for _ in range(games):
        g = s[:POSSIBLE].copy()
        while g[WINNER] == ONGOING:
            _simple_step(g, g[POS], True, TUNING, r)
        wins += g[WINNER] == POLICE_WIN
    return wins


@njit
def _candidates(g, out, black_hides):
    """Legal actions, leaving out obvious wastes of the fugitive's special tickets.

    Double moves are for emergencies. Black tickets are not for rounds 1 and 2, reveal
    rounds, or times when every possible place has only taxis (`black_hides` is False),
    except at a boat station.
    """
    n = legal(g, out)
    if g[TURN] != FUGITIVE:
        return n
    emergency = all_singles_unsafe(g, out, n)
    next_round = g[ROUND] + 1
    black = ((black_hides and next_round > 2 and not _IS_REVEAL[next_round])
             or NEIGHBOUR_COUNT[g[POS], 3] > 0)
    kept = 0
    for i in range(n):
        if (out[i] % 2 and not emergency) or ((out[i] % 8) // 2 == BLACK and not black):
            continue
        out[kept] = out[i]
        kept += 1
    return kept if kept else legal(g, out)


@njit
def search(s, simulations, tuning, r):
    """The most promising action for whoever's turn it is: the one tried most often."""
    actions = np.empty(MAX_LEGAL, dtype=np.int16)
    tried = np.empty(MAX_LEGAL, dtype=np.int64)
    n = search_counts(s, simulations, tuning, r, actions, tried)
    best = 0
    for i in range(n):
        if tried[i] > tried[best]:
            best = i
    return actions[best]


@njit
def search_counts(s, simulations, tuning, r, actions, tried):
    """Fill in the actions considered and how often each was tried. Returns how many."""
    me = s[TURN]
    fugitive_searching = me == FUGITIVE

    places = np.empty(STATIONS, dtype=np.int16)
    count = possible_places(s, places)
    running = np.empty(count, dtype=np.float64)
    total = 0.0
    black_hides = False
    for k in range(count):
        total += tuning[LIKELY + min(max(closest_officer(s, places[k]), 1), 5) - 1]
        running[k] = total
        for t in range(1, 4):
            black_hides |= NEIGHBOUR_COUNT[places[k], t] > 0

    # Node 0 is the present. Children hang off their parent in a linked list.
    action = np.empty(simulations + 1, dtype=np.int16)
    mover = np.zeros(simulations + 1, dtype=np.int8)
    child = np.full(simulations + 1, -1, dtype=np.int32)
    sibling = np.full(simulations + 1, -1, dtype=np.int32)
    visits = np.zeros(simulations + 1, dtype=np.int64)
    value = np.zeros(simulations + 1, dtype=np.float64)
    hint = np.zeros(simulations + 1, dtype=np.float64)
    nodes = 1
    path = np.empty(ROUNDS * (OFFICERS + 1) + 2, dtype=np.int32)
    options = np.empty(MAX_LEGAL, dtype=np.int16)
    node_of = np.empty(MAX_LEGAL, dtype=np.int32)
    g = np.empty(POSSIBLE, dtype=np.int16)
    first_hints = np.zeros(ACTIONS, dtype=np.float64)
    if not fugitive_searching:
        n = legal(s, options)
        scores = np.empty(n, dtype=np.float64)
        coverage(s, options, n, scores)
        low, high = scores.min(), scores.max()
        for i in range(n):
            first_hints[options[i]] = (scores[i] - low) / max(high - low, 1e-9)

    for _ in range(simulations):
        g[:] = s[:POSSIBLE]
        guess = places[min(np.searchsorted(running, uniform(r) * total), count - 1)]
        if not fugitive_searching:
            g[POS] = guess
        decoy, node, depth = guess, 0, 1
        path[0] = 0

        while g[WINNER] == ONGOING:
            if (g[TURN] == FUGITIVE) != fugitive_searching:
                decoy = _simple_step(g, decoy, not fugitive_searching, tuning, r)
                continue
            n = _candidates(g, options, black_hides)
            untried, pick = 0, -1
            for i in range(n):
                at = child[node]
                while at >= 0 and action[at] != options[i]:
                    at = sibling[at]
                node_of[i] = at
                if at < 0:
                    untried += 1
                    if below(r, untried) == 0:
                        pick = i
            is_new = pick >= 0
            if is_new:
                action[nodes], mover[nodes] = options[pick], g[TURN]
                if node == 0:
                    hint[nodes] = first_hints[options[pick]]
                sibling[nodes], child[node] = child[node], nodes
                node = nodes
                nodes += 1
            else:
                best_score = -1.0
                spread = tuning[EXPLORE] * np.sqrt(np.log(visits[node]))
                for i in range(n):
                    at = node_of[i]
                    score = value[at] / visits[at] + spread / np.sqrt(visits[at])
                    score += tuning[HINT] * hint[at] / (visits[at] + 1)
                    if score > best_score:
                        pick, best_score = i, score
                node = node_of[pick]
            path[depth] = node
            depth += 1
            who = g[TURN]
            apply_fast(g, options[pick])
            decoy = _follow(g, options[pick], who, decoy, not fugitive_searching, r)
            if is_new:
                break
        while g[WINNER] == ONGOING:
            decoy = _simple_step(g, decoy, not fugitive_searching, tuning, r)

        police_won = g[WINNER] == POLICE_WIN
        catcher = 0
        if police_won:
            for officer in range(1, OFFICERS + 1):
                if g[POS + officer] == g[POS]:
                    catcher = officer
        for d in range(depth):
            at = path[d]
            visits[at] += 1
            if fugitive_searching:
                value[at] += not police_won
            elif police_won:
                shared = catcher and catcher != mover[at]
                value[at] += 1.0 - tuning[TEAMWORK] * shared

    n, at = 0, child[0]
    while at >= 0:
        actions[n], tried[n] = action[at], visits[at]
        n += 1
        at = sibling[at]
    return n
