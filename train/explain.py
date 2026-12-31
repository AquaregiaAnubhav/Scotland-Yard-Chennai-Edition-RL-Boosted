"""What the trained Mr. X thinks of a position, in terms a player can use."""
import json
from functools import lru_cache

import numpy as np
import torch

from board import DISTANCE, NEIGHBOUR_COUNT, NEIGHBOURS
from bots.common import closest_officer
from engine import action, decode, play
from engine.core import BLACK, FUGITIVE_TICKETS
from engine.jit import ROOT
from train import core
from train.model import batch_from, log_probabilities
from train.play import MODELS, load

ESTIMATES = ROOT / "models" / "estimates.json"
SHOWN = 3
NEWEST = "learned-2"


@lru_cache(maxsize=1)
def _corrections():
    return json.loads(ESTIMATES.read_text(encoding="utf-8")) if ESTIMATES.exists() else {}


def corrected(chance, team, name):
    """His own estimate, adjusted by how such estimates turned out against these police.

    He is overconfident against strong teams and too gloomy against weak ones. A mixed
    team gets the average adjustment of its officers.
    """
    known = _corrections().get(name, {})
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


def _ranked(shares, actions, played):
    """Rows of the favourite moves, always including the move `played`."""
    order = np.argsort(-shares, kind="stable")[:SHOWN].tolist()
    if played is not None:
        chosen = actions.tolist().index(played)
        if chosen not in order:
            order[-1:] = [chosen]
    return order


@torch.no_grad()
def explain_officer(game, played=None):
    """What a trained officer would do on this turn, from public information only."""
    view = core.observe(game.state[None])
    batch = batch_from(view)
    logits, _ = load("police", "learned")(batch)
    shares = log_probabilities(logits, batch)[0][:batch.real].exp().numpy()
    likely, options = core.likelihood(game.state), []
    for row in _ranked(shares, view.actions, played):
        move = decode(int(view.actions[row]))
        if move is None:  # the only choice is to pass
            return {"player": game.turn, "options": []}
        station, ticket, _ = move
        options.append({"station": station, "ticket": ticket, "double": False,
                        "share": round(float(shares[row]), 4),
                        "there": round(float(likely[station]), 4),
                        "reach": round(float(likely[DISTANCE[station] <= 1].sum()), 4),
                        "played": int(view.actions[row]) == played})
    return {"player": game.turn, "options": options}


@torch.no_grad()
def explain(game, team, name=NEWEST, played=None):
    """If `name` is not a trained Mr. X, the newest one gives his view instead.

    His chance of escaping and favourite moves, always including the move `played`."""
    if ("fugitive", name) not in MODELS:
        name = NEWEST
    view = core.observe(game.state[None])
    batch = batch_from(view)
    logits, value = load("fugitive", name)(batch)
    shares = log_probabilities(logits, batch)[0][:batch.real].exp().numpy()
    options = []
    for row in _ranked(shares, view.actions, played):
        station, ticket, double = decode(int(view.actions[row]))
        after = play(game, action(station, ticket, double))
        options.append({"station": station, "ticket": ticket, "double": double,
                        "share": round(float(shares[row]), 4),
                        "nearest": int(closest_officer(game.state, station)),
                        "places": len(after.possible), "waysOn": _ways_on(after),
                        "played": int(view.actions[row]) == played})
    chance = corrected(np.array([(float(value[0]) + 1) / 2]), team, name)[0]
    return {"round": game.round + 1, "chance": round(float(chance), 4), "options": options}
