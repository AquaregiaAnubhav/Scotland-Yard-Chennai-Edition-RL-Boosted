"""What the trained Mr. X thinks of a position, in terms a player can use."""
import json
from functools import lru_cache

import numpy as np
import torch

from board import NEIGHBOUR_COUNT, NEIGHBOURS
from bots.common import closest_officer
from engine import action, decode, play
from engine.core import BLACK, FUGITIVE_TICKETS
from engine.jit import ROOT
from train import core
from train.model import batch_from, log_probabilities
from train.play import _load

ESTIMATES = ROOT / "models" / "estimates.json"
SHOWN = 3


@lru_cache(maxsize=1)
def _corrections():
    return json.loads(ESTIMATES.read_text(encoding="utf-8")) if ESTIMATES.exists() else {}


def corrected(chance, team):
    """His own estimate, adjusted by how such estimates turned out against these police.

    He is overconfident against strong teams and too gloomy against weak ones. A mixed
    team gets the average adjustment of its officers.
    """
    known = _corrections()
    pairs = [known.get(name, known.get("blocker", [1.0, 0.0])) for name in team]
    scale, shift = np.mean(pairs, axis=0)
    chance = np.clip(chance, 1e-4, 1 - 1e-4)
    return 1 / (1 + np.exp(-(scale * np.log(chance / (1 - chance)) + shift)))


def _ways_on(game):
    """Stations he could step to next with the tickets he has left."""
    s, here, police = game.state, game.positions[0], set(game.positions[1:])
    onward = set()
    for t in range(4):
        if s[FUGITIVE_TICKETS + BLACK] > 0 or (t < BLACK and s[FUGITIVE_TICKETS + t] > 0):
            onward |= set(NEIGHBOURS[here, t, :NEIGHBOUR_COUNT[here, t]].tolist())
    return len(onward - police)


@torch.no_grad()
def explain(game, team, played=None):
    """His chance of escaping and favourite moves, always including the move `played`."""
    view = core.observe(game.state[None])
    batch = batch_from(view)
    logits, value = _load()(batch)
    shares = log_probabilities(logits, batch)[0][:batch.real].exp().numpy()
    order = np.argsort(-shares, kind="stable")[:SHOWN].tolist()
    if played is not None:
        chosen = view.actions.tolist().index(played)
        if chosen not in order:
            order[-1:] = [chosen]
    options = []
    for row in order:
        station, ticket, double = decode(int(view.actions[row]))
        after = play(game, action(station, ticket, double))
        options.append({"station": station, "ticket": ticket, "double": double,
                        "share": round(float(shares[row]), 4),
                        "nearest": int(closest_officer(game.state, station)),
                        "places": len(after.possible), "waysOn": _ways_on(after),
                        "played": int(view.actions[row]) == played})
    chance = corrected(np.array([(float(value[0]) + 1) / 2]), team)[0]
    return {"round": game.round + 1, "chance": round(float(chance), 4), "options": options}
