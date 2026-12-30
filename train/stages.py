"""The stages of a training run. Each saves as it goes and carries on if restarted.

`python -m train` uses simple(), against_search() and exam().

everything() is an earlier plan that trained against a network imitating heavy search. The
imitation proved far weaker than the original (Mr. X beat it 98% of the time, against 53%
for the real one), and 1.3 million games against it brought no measurable gain.
"""
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from engine.jit import ROOT
from sim import margin
from train.imitate import Officers, Recorder, fit
from train.model import Policy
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
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["policy"])
    return policy


def simple(folder, target, **options):
    """Learn the game against the quick teams."""
    path = folder / "mr-x-0.pt"
    trainer = Trainer(SIMPLE_TEAMS + MIXED_TEAMS, weights=[.05, .2, .25, .3, .1, .1],
                      seed=100_000_000, **options)
    practise(trainer, path, target, "Quick police")


def record(folder, number, minutes, device, part_seconds=300, **options):
    """Write down heavy search's preferences against the latest Mr. X."""
    name, parts = f"Recording {number}", max(1, round(minutes * 60 / part_seconds))
    fugitive = load_policy(folder / f"mr-x-{number - 1}.pt")
    games = escapes = 0
    for part in range(parts):
        path = folder / f"record-{number}-{part:03}.npz"
        if not path.exists():
            seed = 1_500_000_000 + number * 100_000_000 + part * 1_000_000
            recorder = Recorder(fugitive, seed, device=device, **options)
            recorder.run(path, seconds=part_seconds)
        with np.load(path) as saved:
            games, escapes = games + int(saved["games"]), escapes + int(saved["escapes"])
        if part % 3 == 2 or part == parts - 1:
            log(f"{name}: part {part + 1} of {parts}, Mr. X escaped {escapes} of {games} games")


def imitate(folder, number, device, **options):
    """Teach a network to play like the recorded police."""
    path = folder / f"officers-{number}.pt"
    if path.exists():
        return
    records = [p for n in range(1, number + 1) for p in sorted(folder.glob(f"record-{n}-*.npz"))]
    earlier = folder / f"officers-{number - 1}.pt"
    start = torch.load(earlier, map_location="cpu")["policy"] if earlier.exists() else None
    policy, _, best = fit(records, device=device, start=start,
                          report=lambda text: log(f"Imitation {number}: {text}"), **options)
    torch.save({"policy": policy.state_dict(), **best}, path)


def sharpen(folder, number, target, device, **options):
    """Train Mr. X against the imitation, keeping the quick teams in the mix."""
    officers = Officers(load_policy(folder / f"officers-{number}.pt"), device)
    teams = [("imitation",) * 5, ("imitation", "blocker", "imitation", "net", "imitation"),
             *SIMPLE_TEAMS[1:], *MIXED_TEAMS]
    trainer = Trainer(teams, weights=[.6, .1, .05, .08, .1, .035, .035], device=device,
                      officers=officers, seed=100_000_000 + number * 200_000_000, rate=5e-4,
                      **options)
    trainer.policy.load_state_dict(load_policy(folder / f"mr-x-{number - 1}.pt").state_dict())
    wins = trainer.evaluate(teams[0], 1000, CHECK_SEED)
    log(f"Round {number}: Mr. X starts with {wins:.0%} wins against the imitation")
    practise(trainer, folder / f"mr-x-{number}.pt", target, f"Round {number}", team=teams[0])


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


def everything(folder=RUNS, device="xpu", first_games=1_000_000, games=(1_500_000, 2_000_000),
               minutes=(80, 60), papers=(("search-light", 500), ("search-medium", 250),
                                         ("search-heavy", 1000)),
               trainer={}, recorder={}, fitting={}):
    folder = Path(folder)
    simple(folder, first_games, device=device, **trainer)
    for number, (count, length) in enumerate(zip(games, minutes), start=1):
        record(folder, number, length, device, **recorder)
        imitate(folder, number, device, **fitting)
        sharpen(folder, number, count, device, **trainer)
    exam(folder, f"mr-x-{len(games)}", device, papers)
    log("Everything is finished")
