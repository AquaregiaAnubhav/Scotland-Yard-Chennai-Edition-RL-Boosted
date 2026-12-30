"""Study the trained Mr. X over many games: python -m train.study (about 25 minutes).

Writes how reliable his estimates are, his habits, and his narrowest escapes.
"""
import json

import numpy as np
import torch

from bots.common import closest_officer
from engine.core import MID_DOUBLE, ONGOING, POSSIBLE, ROUND, WINNER, FUGITIVE_WINS, POS
from engine.jit import ROOT
from train import core
from train.explain import ESTIMATES, NEWEST
from train.games import Games
from train.model import batch_from
from train.play import Best, load

HABITS = ROOT / "results" / "habits.json"
ESCAPES = ROOT / "results" / "escapes.json"
SEED = 900_000_000
_COLUMNS = ("game", "round", "ticket", "double", "station", "nearest", "places", "second",
            "chance")


@torch.no_grad()
def play(name, team, games, seed):
    """Play `games` games. Gives one row per decision by Mr. X, and which games he escaped."""
    policy = load("fugitive", name)
    networks = {"learned": Best("police", "learned")} if "learned" in team else None
    table = Games(games, [team], seed, networks=networks)
    number, escaped, rows = np.arange(games), np.zeros(games, dtype=bool), []
    while len(number):
        view = core.observe(table.states)
        logits, value = policy(batch_from(view))
        logits = logits.numpy()
        moves = np.array([view.actions[a + logits[a:b].argmax()]
                          for a, b in zip(view.starts[:-1], view.starts[1:])], dtype=np.int64)
        s = table.states
        rows.append(np.stack([
            number, s[:, ROUND] + 1, (moves % 8) // 2, moves % 2, moves // 8 + 1,
            [closest_officer(g, g[POS]) for g in s], s[:, POSSIBLE:].sum(1), s[:, MID_DOUBLE],
            (value.numpy() + 1) / 2], axis=1))
        table.apply(moves)
        table.run_police()
        over = table.states[:, WINNER] != ONGOING
        escaped[number[over]] = table.states[over, WINNER] == FUGITIVE_WINS
        table.keep(np.flatnonzero(~over))
        number = number[~over]
    data = np.concatenate(rows)
    out = {name: data[:, i].astype(int) for i, name in enumerate(_COLUMNS[:-1])}
    return {**out, "chance": data[:, -1]}, escaped


def fit_correction(chance, result, steps=50):
    """Scale and shift, on the log-odds scale, that best match estimates to results."""
    chance = np.clip(chance, 1e-4, 1 - 1e-4)
    x = np.stack([np.log(chance / (1 - chance)), np.ones_like(chance)], axis=1)
    start = np.array([1.0, 0.0])

    def misfit(w):  # held lightly near "no change"
        odds = x @ w
        return (np.logaddexp(0, odds) - result * odds).sum() + ((w - start) ** 2).sum() / 2
    w = start
    for _ in range(steps):  # Newton's method, shortening any step that makes things worse
        p = 1 / (1 + np.exp(-x @ w))
        slope = x.T @ (p - result) + (w - start)
        curve = (x * (p * (1 - p))[:, None]).T @ x + np.eye(2)
        move, size = np.linalg.solve(curve, slope), 1.0
        while misfit(w - size * move) > misfit(w) and size > 1e-6:
            size /= 2
        w = w - size * move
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
    return [{"seed": int(seed + g), "police": [police] * 5, "fugitive": NEWEST, "round": at[g]} for g in best]


PLANS = (("random", 1000), ("chaser", 3000), ("net", 3000), ("blocker", 3000), ("search-light", 1000),
         ("search-medium", 300), ("search-heavy", 300), ("learned", 3000))


def main():
    torch.set_num_threads(6)
    corrections = {}
    for name in ("learned", NEWEST):
        studied = {}
        corrections[name] = {}
        for police, games in PLANS:
            rows, escaped = studied[police] = play(name, [police] * 5, games, SEED)
            corrections[name][police] = fit_correction(rows["chance"], escaped[rows["game"]])
            print(f"{name} against {police}: escaped {escaped.mean():.0%} of {games}", flush=True)
    # Habits and escapes describe the newest one, against the opponents that test him.
    ESTIMATES.write_text(json.dumps(corrections, indent=1) + "\n", encoding="utf-8")
    escapes = (narrow_escapes(*studied["learned"], "learned", SEED, 3)
               + narrow_escapes(*studied["search-heavy"], "search-heavy", SEED, 2))
    ESCAPES.write_text(json.dumps(escapes, indent=1) + "\n", encoding="utf-8")
    strong = [studied[p] for p in ("search-light", "search-medium", "search-heavy", "learned")]
    together = {column: np.concatenate([rows[column] for rows, _ in strong]) for column in _COLUMNS}
    HABITS.write_text(json.dumps(habits(together, np.concatenate([e for _, e in strong])), indent=1)
                      + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
