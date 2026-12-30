"""Study the trained Mr. X over many games: python -m train.study (about 15 minutes).

Writes how reliable his estimates are, his habits, and his narrowest escapes.
"""
import json

import numpy as np
import torch

from bots.common import closest_officer
from engine.core import MID_DOUBLE, ONGOING, POSSIBLE, ROUND, WINNER, FUGITIVE_WINS, POS
from engine.jit import ROOT
from train import core
from train.explain import ESTIMATES
from train.games import Games
from train.model import batch_from
from train.play import _load

HABITS = ROOT / "results" / "habits.json"
ESCAPES = ROOT / "results" / "escapes.json"
SEED = 900_000_000
_COLUMNS = ("game", "round", "ticket", "double", "station", "nearest", "places", "second",
            "chance")


@torch.no_grad()
def play(team, games, seed):
    """Play `games` games. Gives one row per decision by Mr. X, and which games he escaped."""
    table = Games(games, [team], seed)
    bots = table._bots
    number, escaped, rows = np.arange(games), np.zeros(games, dtype=bool), []
    while len(number):
        view = core.observe(table.states)
        logits, value = _load()(batch_from(view))
        logits = logits.numpy()
        moves = np.array([view.actions[a + logits[a:b].argmax()]
                          for a, b in zip(view.starts[:-1], view.starts[1:])], dtype=np.int64)
        s = table.states
        rows.append(np.stack([
            number, s[:, ROUND] + 1, (moves % 8) // 2, moves % 2, moves // 8 + 1,
            [closest_officer(g, g[POS]) for g in s], s[:, POSSIBLE:].sum(1), s[:, MID_DOUBLE],
            (value.numpy() + 1) / 2], axis=1))
        table.apply(moves)
        core.run_bots(table.states, table.rngs, table.team, bots)
        over = table.states[:, WINNER] != ONGOING
        escaped[number[over]] = table.states[over, WINNER] == FUGITIVE_WINS
        table.keep(np.flatnonzero(~over))
        number = number[~over]
    data = np.concatenate(rows)
    out = {name: data[:, i].astype(int) for i, name in enumerate(_COLUMNS[:-1])}
    return {**out, "chance": data[:, -1]}, escaped


def fit_correction(chance, result, steps=200):
    """Scale and shift, on the log-odds scale, that best match estimates to results."""
    chance = np.clip(chance, 1e-4, 1 - 1e-4)
    x = np.stack([np.log(chance / (1 - chance)), np.ones_like(chance)], axis=1)
    w = np.array([1.0, 0.0])
    for _ in range(steps):  # Newton's method, held lightly near "no change"
        p = 1 / (1 + np.exp(-x @ w))
        slope = x.T @ (p - result) + (w - [1.0, 0.0])
        curve = (x * (p * (1 - p))[:, None]).T @ x + np.eye(2)
        w = w - np.linalg.solve(curve, slope)
    return [round(float(v), 4) for v in w]


def habits(rows, escaped):
    """The patterns worth copying, as plain numbers."""
    r, black, first = rows["round"], rows["ticket"] == 3, rows["second"] == 0
    double = rows["double"] == 1
    visits = np.bincount(rows["station"], minlength=200)
    close, near = rows["nearest"] == 1, rows["nearest"] == 2
    after_reveal = np.isin(r, [4, 9, 14, 19])
    unseen_next = ~np.isin(r, [3, 8, 13, 18, 24])

    def share(what, where):
        return round(float(what[where].mean()), 4) if where.any() else None
    return {
        "games": len(escaped), "escaped": round(float(escaped.mean()), 4),
        "blackByRound": [share(black, r == n) or 0.0 for n in range(1, 25)],
        "blackAfterReveal": share(black, after_reveal),
        "blackOtherwise": share(black, ~after_reveal & unseen_next),
        "blackOnReveal": share(black, ~unseen_next),
        "doubleWhenClose": share(double, close & first), "doubleWhenNear": share(double, near & first),
        "doubleWhenFar": share(double, ~close & ~near & first),
        "stations": [{"station": int(s), "visits": int(visits[s])} for s in np.argsort(-visits)[:12]],
    }


def narrow_escapes(rows, escaped, police, seed, count=5):
    """Games he won after his own estimate had fallen lowest."""
    lowest = np.ones(len(escaped))
    np.minimum.at(lowest, rows["game"], rows["chance"])
    at = {g: int(rows["round"][np.flatnonzero((rows["game"] == g) & (rows["chance"] == lowest[g]))[0]])
          for g in np.flatnonzero(escaped)}
    best = sorted(at, key=lambda g: lowest[g])[:count]
    return [{"seed": int(seed + g), "police": [police] * 5, "round": at[g]} for g in best]


def main():
    torch.set_num_threads(6)
    corrections, studied = {}, []
    for police, games in (("random", 1000), ("chaser", 3000), ("net", 3000), ("blocker", 3000),
                          ("search-light", 1500), ("search-medium", 300), ("search-heavy", 300)):
        rows, escaped = play([police] * 5, games, SEED)
        corrections[police] = fit_correction(rows["chance"], escaped[rows["game"]])
        print(f"{police}: escaped {escaped.mean():.0%} of {games}, correction {corrections[police]}",
              flush=True)
        if police.startswith("search"):
            studied.append((rows, escaped))
    ESTIMATES.write_text(json.dumps(corrections, indent=1) + "\n", encoding="utf-8")
    ESCAPES.write_text(json.dumps(narrow_escapes(*studied[-1], "search-heavy", SEED), indent=1) + "\n",
                       encoding="utf-8")
    together = {name: np.concatenate([rows[name] for rows, _ in studied]) for name in _COLUMNS}
    HABITS.write_text(json.dumps(habits(together, np.concatenate([e for _, e in studied])), indent=1)
                      + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
