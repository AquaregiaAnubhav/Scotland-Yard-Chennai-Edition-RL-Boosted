"""The stages of a training run. Each saves as it goes and carries on if restarted.

`python -m train` uses simple(), against_search() and exam(). Training both sides in turn is
in train.rivals.
"""
import time
from datetime import datetime
from pathlib import Path

import torch

from engine.jit import ROOT
from sim import margin
from train.model import Policy, load_weights
from train.ppo import Trainer

RUNS = ROOT / "runs"
SIMPLE_TEAMS = [(name,) * 5 for name in ("random", "chaser", "net", "blocker")]
MIXED_TEAMS = [("net", "net", "blocker", "blocker", "chaser"), ("blocker", "chaser", "net", "blocker", "net")]
CHECK_SEED = 500_000_000   # games used only for judging, never for training
EXAM_SEED = 600_000_000
SAVE_EVERY = 120           # seconds


def log(message):
    line = f"{datetime.now():%H:%M:%S}  {message}"
    print(line, flush=True)
    RUNS.mkdir(exist_ok=True)
    with open(RUNS / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def practise(trainer, path, games, name, team=("blocker",) * 5, check_every=300):
    """Train until `games` games have been played, saving to `path`. Progress is judged on `team`."""
    path = Path(path)
    if path.exists():
        trainer.load(path)
        log(f"{name}: carrying on from {trainer.games_played:,} games")
    saved = checked = time.monotonic()
    first_rate = trainer.rate
    if trainer.games_played >= games:
        return
    while trainer.games_played < games:
        done = trainer.games_played / games
        trainer.optimiser.param_groups[0]["lr"] = first_rate * max(0.1, 1 - done)
        trainer.iterate()
        now = time.monotonic()
        if now - saved > SAVE_EVERY:
            trainer.save(path)
            saved = now
        if now - checked > check_every:
            wins = trainer.evaluate(team, 1000, CHECK_SEED)
            log(f"{name}: {trainer.games_played:,} of {games:,} games, "
                f"wins {wins:.0%} against {team[0]}")
            checked = time.monotonic()
    trainer.save(path)
    log(f"{name}: finished")


def load_policy(path):
    policy = Policy()
    load_weights(policy, torch.load(path, map_location="cpu", weights_only=False)["policy"])
    return policy


def simple(folder, target, **options):
    """Learn the game against the quick teams."""
    path = folder / "mr-x-0.pt"
    trainer = Trainer(SIMPLE_TEAMS + MIXED_TEAMS, weights=[.05, .2, .25, .3, .1, .1],
                      seed=100_000_000, **options)
    practise(trainer, path, target, "Quick police")


def against_search(folder, minutes, device="cpu", **options):
    """Train against real light search police. Slow games, but no imitation to exploit."""
    path = folder / "mr-x-search.pt"
    light = "search-light"
    teams = [(light,) * 5, (light, "blocker", light, "net", light), *SIMPLE_TEAMS[2:]]
    options = {"games": 384, "steps": 32, "batch": 2048, "rate": 3e-4, "undecided": 0.003, **options}
    trainer = Trainer(teams, weights=[.75, .1, .05, .1], device=device, seed=700_000_000, **options)
    if path.exists():
        trainer.load(path)
        log(f"Real search police: carrying on from {trainer.games_played:,} games")
    else:
        trainer.policy.load_state_dict(load_policy(folder / "mr-x-0.pt").state_dict())
    minutes_done = trainer.minutes
    start = saved = checked = time.monotonic()
    while trainer.minutes < minutes:
        trainer.iterate()
        now = time.monotonic()
        trainer.minutes = minutes_done + (now - start) / 60
        if now - saved > SAVE_EVERY:
            trainer.save(path)
            saved = now
        if now - checked > 1200:
            wins = trainer.evaluate(teams[0], 600, CHECK_SEED)
            log(f"Real search police: {trainer.minutes:.0f} of {minutes} minutes, "
                f"{trainer.games_played:,} games, wins {wins:.1%} against {light}")
            checked = time.monotonic()
    trainer.save(path)


def exam(folder, name, device, papers):
    """Mr. X against real search police he never trained on, in games kept for this."""
    trainer = Trainer(SIMPLE_TEAMS[:1], games=1, device=device)
    trainer.policy.load_state_dict(load_policy(folder / f"{name}.pt").state_dict())
    for police, games in papers:
        wins = played = 0
        while played < games:
            count = min(250, games - played)
            wins += round(count * trainer.evaluate((police,) * 5, count, EXAM_SEED + played,
                                                   best_move=True))
            played += count
            low, high = margin(wins, played)
            log(f"Exam of {name} against {police}: {wins} wins in {played} games, {wins / played:.0%} "
                f"(likely {low:.0%} to {high:.0%})")
