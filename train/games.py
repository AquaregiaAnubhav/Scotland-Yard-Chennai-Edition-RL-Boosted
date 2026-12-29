"""Many games played side by side, always waiting for Mr. X to move.

Officers are ordinary bots by name, or "imitation" for a network that plays police.
"""
import numba
import numpy as np

from bots import bot_number
from engine.cores import FAST_CPUS
from train import core

numba.set_num_threads(min(len(FAST_CPUS), numba.config.NUMBA_NUM_THREADS))


class Games:
    """`teams` lists police line-ups. Each new game draws one, by `weights`."""

    def __init__(self, count, teams, seed, weights=None, officers=None):
        self._stride = count
        self._seeds = np.arange(seed, seed + count, dtype=np.int64)
        self._officers = officers
        self.set_teams(teams, weights)
        self.states, self.rngs, self.team = core.begin(self._seeds, self._cumulative)

    def set_teams(self, teams, weights=None):
        """Change the opponents. Games already under way keep the same place in the list."""
        self.teams = [tuple(team) for team in teams]
        self._bots = np.array([[self._number(b) for b in team] for team in self.teams])
        self._cumulative = np.cumsum(np.ones(len(teams)) if weights is None
                                     else np.asarray(weights, dtype=np.float64))

    def _number(self, bot):
        if bot != "imitation":
            return bot_number(bot, "police")
        if self._officers is None:
            raise ValueError("imitation officers need a network")
        return core.NETWORK

    def observe(self):
        return core.observe(self.states)

    def apply(self, actions):
        core.apply_all(self.states, np.arange(len(self.states)), np.asarray(actions, np.int64))

    def finish(self):
        return core.finish(self.states, self.rngs, self.team, self._seeds, self._cumulative,
                           self._stride)

    def step(self, actions):
        """Play Mr. X's actions and the police replies.

        Gives rewards, which games ended, and the team each was played against.
        """
        self.apply(actions)
        while True:
            rows = np.flatnonzero(core.run_bots(self.states, self.rngs, self.team, self._bots))
            if not len(rows):
                return self.finish()
            rngs = self.rngs[rows]
            chosen = self._officers(core.observe(self.states[rows]), rngs)
            self.rngs[rows] = rngs
            core.apply_all(self.states, rows, chosen.astype(np.int64))

    def keep(self, rows):
        """Drop every game not in `rows`."""
        self.states, self.rngs, self.team, self._seeds = (
            x[rows] for x in (self.states, self.rngs, self.team, self._seeds))

    def snapshot(self):
        return {"states": self.states.copy(), "rngs": self.rngs.copy(), "team": self.team.copy(),
                "seeds": self._seeds.copy()}

    def restore(self, saved):
        self.states, self.rngs, self.team, self._seeds = (
            saved[k].copy() for k in ("states", "rngs", "team", "seeds"))
