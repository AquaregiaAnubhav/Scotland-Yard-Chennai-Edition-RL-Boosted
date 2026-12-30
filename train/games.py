"""Many games played side by side, waiting for the side in training to move.

Players are ordinary bots by name, or networks.
"""
import numba
import numpy as np
import torch

from bots import bot_number
from engine.core import TURN
from engine.cores import FAST_CPUS
from train import core
from train.model import batch_from

numba.set_num_threads(min(len(FAST_CPUS), numba.config.NUMBA_NUM_THREADS))


class NetworkPlayer:
    """Plays moves for either side with a network.

    `sharpness` above 1 favours its first choice more, and `best` always takes it.
    """

    def __init__(self, policy, device="cpu", sharpness=1.0, best=False):
        self.policy, self.device = policy.to(device), device
        self.sharpness = 1e4 if best else sharpness

    @torch.no_grad()
    def __call__(self, view, rngs):
        logits, _ = self.policy(batch_from(view, self.device))
        logits = logits[:len(view.actions)].cpu().numpy() * self.sharpness
        picks, _ = core.sample(logits, view.starts, rngs)
        return view.actions[picks].astype(np.int64)


class _Table:
    """What both sides' games share. Each new game draws one of `self.teams`, by weight."""

    def _start(self, count, seed, weights):
        self._stride = count
        self._seeds = np.arange(seed, seed + count, dtype=np.int64)
        self._cumulative = np.cumsum(np.ones(len(self.teams)) if weights is None
                                     else np.asarray(weights, dtype=np.float64))
        self.states, self.rngs, self.team = core.begin(self._seeds, self._cumulative)

    def observe(self):
        return core.observe(self.states)

    def apply(self, actions):
        core.apply_all(self.states, np.arange(len(self.states)), np.asarray(actions, np.int64))

    def finish(self):
        return core.finish(self.states, self.rngs, self.team, self._seeds, self._cumulative,
                           self._stride)

    def _network_moves(self, rows, player):
        rngs = self.rngs[rows]
        chosen = player(core.observe(self.states[rows]), rngs)
        self.rngs[rows] = rngs
        core.apply_all(self.states, rows, chosen)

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


class Games(_Table):
    """Always waiting for Mr. X. `teams` are police line-ups: bot names, or keys of `networks`."""

    def __init__(self, count, teams, seed, weights=None, networks=None):
        self._networks = networks or {}
        self._names = list(self._networks)
        self.teams = [tuple(team) for team in teams]
        self.bots = np.array([[self._number(b) for b in team] for team in self.teams])
        self._start(count, seed, weights)

    def _number(self, bot):
        return -1 - self._names.index(bot) if bot in self._networks else bot_number(bot, "police")

    def run_fugitive(self, bot, player=None):
        """Play Mr. X's move with one bot number (as an array), or with `player` if it is -1."""
        while True:
            rows = np.flatnonzero(core.run_fugitives(self.states, self.rngs, self.team * 0, bot))
            if not len(rows):
                return
            self._network_moves(rows, player)

    def run_police(self):
        """Play every officer's move, stopping games that end."""
        while True:
            rows = np.flatnonzero(core.run_bots(self.states, self.rngs, self.team, self.bots))
            if not len(rows):
                return
            player = self.bots[self.team[rows], self.states[rows, TURN] - 1]
            for number in np.unique(player):
                self._network_moves(rows[player == number], self._networks[self._names[-1 - number]])

    def step(self, actions):
        """Play Mr. X's actions and the police replies.

        Gives rewards, which games ended, and the team each was played against.
        """
        self.apply(actions)
        self.run_police()
        return self.finish()


class PoliceGames(_Table):
    """Always waiting for an officer. `opponents` are fugitive bot names or NetworkPlayers.

    All five officers are played by the side in training and share one result.
    """

    def __init__(self, count, opponents, seed, weights=None):
        self.teams = list(opponents)
        self._bots = np.array([bot_number(o, "fugitive") if isinstance(o, str) else -1
                               for o in opponents])
        self._start(count, seed, weights)
        self._run_fugitives()

    def _run_fugitives(self):
        while True:
            rows = np.flatnonzero(core.run_fugitives(self.states, self.rngs, self.team, self._bots))
            if not len(rows):
                return
            for number in np.unique(self.team[rows]):
                self._network_moves(rows[self.team[rows] == number], self.teams[number])

    def step(self, actions):
        """Play one officer's move in each game, then Mr. X if it is his turn."""
        self.apply(actions)
        self._run_fugitives()
        reward, done, played = self.finish()
        self._run_fugitives()  # new games begin with Mr. X
        return -reward, done, played
