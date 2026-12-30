"""The trained networks as ordinary strategies. They always play the move they rate highest."""
import threading

import numba
import numpy as np
import torch

from bots import FUGITIVE_BOTS
from engine.core import ONGOING, ROUND, WINNER
from engine.cores import FAST_CPUS
from engine.jit import ROOT
from sim.core import _ending
from train import core
from train.games import Games
from train.model import Policy, batch_from, load_weights

MODELS = {("fugitive", "learned"): "mr-x.pt", ("fugitive", "learned-2"): "mr-x-2.pt",
          ("police", "learned"): "police.pt"}
TOGETHER = 1024   # games played side by side

_lock = threading.Lock()
_loaded = {}


def load(side, name):
    with _lock:
        if (side, name) not in _loaded:
            policy = Policy()
            path = ROOT / "models" / MODELS[side, name]
            load_weights(policy, torch.load(path, map_location="cpu", weights_only=True)["policy"])
            _loaded[side, name] = policy.eval()
    return _loaded[side, name]


class Best:
    """Plays a network's favourite move. Uses no random numbers, so games replay exactly."""

    def __init__(self, side, name):
        self.policy = load(side, name)

    @torch.no_grad()
    def __call__(self, view, rngs=None):
        logits = self.policy(batch_from(view))[0].numpy()
        return np.array([view.actions[a + logits[a:b].argmax()]
                         for a, b in zip(view.starts[:-1], view.starts[1:])], dtype=np.int64)


def best_move(state, side, name):
    return int(Best(side, name)(core.observe(state[None]))[0])


def play_batch(games, team, fugitive, seed, on_progress):
    """Winner, round and ending of each game, as sim.core.play_batch gives. None if cancelled."""
    numba.set_num_threads(min(len(FAST_CPUS), numba.config.NUMBA_NUM_THREADS))
    number = FUGITIVE_BOTS[fugitive]
    player = Best("fugitive", fugitive) if number is None else None
    bot = np.array([-1 if number is None else number])
    networks = {name: Best("police", name) for name in set(team) if ("police", name) in MODELS}
    columns = np.zeros((3, games), dtype=np.int8)
    finished = 0
    for first in range(0, games, TOGETHER):
        count = min(TOGETHER, games - first)
        table = Games(count, [team], seed + first, networks=networks)
        rows = np.arange(first, first + count)
        while len(rows):
            table.run_fugitive(bot, player)
            table.run_police()
            over = table.states[:, WINNER] != ONGOING
            for i in np.flatnonzero(over):
                s = table.states[i]
                columns[:, rows[i]] = s[WINNER], s[ROUND], _ending(s)
            table.keep(np.flatnonzero(~over))
            rows = rows[~over]
            finished += int(over.sum())
            if not on_progress(finished):
                return None
    return columns
