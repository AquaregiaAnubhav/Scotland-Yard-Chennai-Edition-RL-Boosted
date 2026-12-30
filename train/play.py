"""The trained Mr. X as an ordinary strategy. He always plays the move he rates highest."""
import threading

import numba
import numpy as np
import torch

from bots import bot_number
from engine.core import ONGOING, WINNER
from engine.cores import FAST_CPUS
from engine.jit import ROOT
from sim.core import _ending
from train import core
from train.games import Games
from train.model import Policy, batch_from

MODEL = ROOT / "models" / "mr-x.pt"
TOGETHER = 1024   # games played side by side

_lock = threading.Lock()
_policy = None


def _load():
    global _policy
    with _lock:
        if _policy is None:
            policy = Policy()
            policy.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True)["policy"])
            _policy = policy.eval()
    return _policy


@torch.no_grad()
def best_moves(states):
    view = core.observe(states)
    logits = _load()(batch_from(view))[0].numpy()
    return np.array([view.actions[a + logits[a:b].argmax()]
                     for a, b in zip(view.starts[:-1], view.starts[1:])], dtype=np.int64)


def play_batch(games, team, seed, on_progress):
    """Winner, round and ending of each game, as sim.core.play_batch gives. None if cancelled."""
    numba.set_num_threads(min(len(FAST_CPUS), numba.config.NUMBA_NUM_THREADS))
    bots = np.array([[bot_number(name, "police") for name in team]])
    columns = np.zeros((3, games), dtype=np.int8)
    finished = 0
    for first in range(0, games, TOGETHER):
        count = min(TOGETHER, games - first)
        table, number = Games(count, [team], seed + first), np.arange(first, first + count)
        while len(number):
            table.apply(best_moves(table.states))
            core.run_bots(table.states, table.rngs, table.team, bots)
            over = table.states[:, WINNER] != ONGOING
            for row in np.flatnonzero(over):
                s = table.states[row]
                columns[:, number[row]] = s[WINNER], s[core.ROUND], _ending(s)
            table.keep(np.flatnonzero(~over))
            number = number[~over]
            finished += int(over.sum())
            if not on_progress(finished):
                return None
    return columns
