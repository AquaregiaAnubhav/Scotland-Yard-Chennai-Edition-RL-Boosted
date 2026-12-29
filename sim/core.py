"""Compiled batch play: many whole games at once, spread over the cores."""
import numpy as np
from numba import prange

from bots.core import choose
from engine.core import (FUGITIVE_WINS, OFFICERS, ONGOING, POS, ROUND, ROUNDS, TURN, WINNER,
                         apply, deal)
from engine.jit import njit
from engine.rng import seeded

CAPTURED, TRAPPED, SURVIVED, POLICE_STUCK = range(4)


@njit
def play_out(s, bots, r):
    while s[WINNER] == ONGOING:
        apply(s, choose(s, bots[s[TURN]], r))


@njit
def _ending(s):
    if s[WINNER] == FUGITIVE_WINS:
        return SURVIVED if s[ROUND] == ROUNDS else POLICE_STUCK
    for officer in range(1, OFFICERS + 1):
        if s[POS + officer] == s[POS]:
            return CAPTURED
    return TRAPPED


@njit(parallel=True)
def play_batch(games, bots, first_seed):
    """`bots` holds six strategy numbers: the fugitive's, then officers 1 to 5."""
    winners = np.empty(games, dtype=np.int8)
    rounds = np.empty(games, dtype=np.int8)
    endings = np.empty(games, dtype=np.int8)
    for i in prange(games):
        s = deal(seeded(first_seed + i, 0))
        play_out(s, bots, seeded(first_seed + i, 1))
        winners[i], rounds[i], endings[i] = s[WINNER], s[ROUND], _ending(s)
    return winners, rounds, endings
