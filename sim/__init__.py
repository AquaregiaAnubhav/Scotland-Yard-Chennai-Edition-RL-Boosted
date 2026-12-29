"""Run many games without graphics and count who wins."""
import math
from dataclasses import dataclass

import numba
import numpy as np

from bots import bot_number
from engine import FUGITIVE_WINS, POLICE_WIN
from engine.cores import FAST_CPUS
from sim import core

ENDINGS = ("captured", "trapped", "survived", "police stuck")
DEFAULT_THREADS = len(FAST_CPUS)


@dataclass(frozen=True, eq=False)
class Result:
    """One entry per game. Game i used seed `first_seed + i` and can be replayed."""
    first_seed: int
    winners: np.ndarray
    rounds: np.ndarray
    ending_codes: np.ndarray

    @property
    def games(self):
        return len(self.winners)

    @property
    def police_wins(self):
        return int((self.winners == POLICE_WIN).sum())

    @property
    def fugitive_wins(self):
        return int((self.winners == FUGITIVE_WINS).sum())

    @property
    def endings(self):
        return {name: int((self.ending_codes == i).sum()) for i, name in enumerate(ENDINGS)}

    @property
    def average_capture_round(self):
        """Average round of police wins, or None if there were none."""
        caught = self.rounds[self.winners == POLICE_WIN]
        return float(caught.mean()) if len(caught) else None


def line_up(police):
    """Five checked strategy names from one name or a list of five."""
    team = [police] * 5 if isinstance(police, str) else list(police)
    if len(team) != 5:
        raise ValueError(f"need 5 police strategies, got {len(team)}")
    for name in team:
        bot_number(name, "police")
    return team


def simulate(games, police, fugitive, seed=0, threads=None):
    """Play `games` games. `police` is one strategy name, or a list of five."""
    bots = np.array([bot_number(fugitive, "fugitive")]
                    + [bot_number(name, "police") for name in line_up(police)])
    threads = min(threads or DEFAULT_THREADS, numba.config.NUMBA_NUM_THREADS)
    before = numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        return Result(seed, *core.play_batch(games, bots, seed))
    finally:
        numba.set_num_threads(before)


def margin(wins, games):
    """95% range for the true win rate (Wilson interval)."""
    z, p = 1.959964, wins / games
    centre = p + z * z / (2 * games)
    spread = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games))
    scale = 1 + z * z / games
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)
