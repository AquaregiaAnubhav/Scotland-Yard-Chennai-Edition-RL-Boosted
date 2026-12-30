"""Both sides learn in turn: python -m train.rivals. Run it again to carry on.

Each round trains the police against every Mr. X so far, then a new Mr. X against every
police team so far. Half of the games are against the newest rival. Older ones and a few
hand-written bots stay in the mix so that neither side forgets how to beat them.
"""
import argparse
import time

import torch

from engine.cores import FAST_CPUS
from train.arena import escape_rate
from train.awake import stay_awake
from train.games import NetworkPlayer, PoliceGames
from train.ppo import Trainer
from train.stages import CHECK_SEED, EXAM_SEED, RUNS, SAVE_EVERY, load_policy, log

OLD_FUGITIVES = ("mr-x-0", "mr-x-search")
START_POLICE = "officers-1"


def _mixture(old, bots, bot_share):
    """Weights: half to the newest rival, `bot_share` to the bots, the rest to older rivals."""
    if old == 1:
        return [1 - bot_share] + [bot_share / bots] * bots
    return ([(0.5 - bot_share) / (old - 1)] * (old - 1) + [0.5] + [bot_share / bots] * bots)


def _train(trainer, path, minutes, name, check, first_rate):
    """Train for a set time, saving to `path`.part.pt until it is finished."""
    part = path.with_suffix(".part.pt")
    if part.exists():
        trainer.load(part)
        log(f"{name}: carrying on after {trainer.minutes:.0f} minutes")
    before, start = trainer.minutes, time.monotonic()
    saved = checked = start
    while trainer.minutes < minutes:
        trainer.optimiser.param_groups[0]["lr"] = first_rate * max(0.2, 1 - trainer.minutes / minutes)
        trainer.iterate()
        now = time.monotonic()
        trainer.minutes = before + (now - start) / 60
        if now - saved > SAVE_EVERY:
            trainer.save(part)
            saved = now
        if now - checked > 600:
            log(f"{name}: {trainer.minutes:.0f} of {minutes} minutes, {trainer.games_played:,} games, "
                f"{check()}")
            checked = time.monotonic()
    log(f"{name}: finished after {trainer.games_played:,} games, {check()}")
    trainer.save(path)
    part.unlink(missing_ok=True)


def train_police(folder, number, device, minutes, check_games, options):
    path = folder / f"police-{number}.pt"
    if path.exists():
        return
    names = [*OLD_FUGITIVES, *(f"rival-{n}" for n in range(1, number))]
    opponents = [NetworkPlayer(load_policy(folder / f"{n}.pt"), device) for n in names]
    options = dict(options)
    table = PoliceGames(options.pop("games"), [*opponents, "ghost", "runner"],
                        seed=1_000_000_000 + number * 50_000_000,
                        weights=_mixture(len(names), 2, 0.1))
    trainer = Trainer(table=table, device=device, seed=number, **options)
    start = START_POLICE if number == 1 else f"police-{number - 1}"
    if (folder / f"{start}.pt").exists():  # only a head start, so it may be missing
        trainer.policy.load_state_dict(load_policy(folder / f"{start}.pt").state_dict())
    newest = NetworkPlayer(load_policy(folder / f"{names[-1]}.pt"), device, best=True)

    def check():
        us = {"us": NetworkPlayer(trainer.policy, device, best=True)}
        caught = 1 - escape_rate(newest, ("us",) * 5, check_games, CHECK_SEED, us)
        return f"catching {names[-1]} in {caught:.0%} of games"
    _train(trainer, path, minutes, f"Police {number}", check, trainer.rate)


def train_fugitive(folder, number, device, minutes, check_games, options):
    path = folder / f"rival-{number}.pt"
    if path.exists():
        return
    names = [f"police-{n}" for n in range(1, number + 1)]
    networks = {n: NetworkPlayer(load_policy(folder / f"{n}.pt"), device) for n in names}
    teams = [*((n,) * 5 for n in names), ("blocker",) * 5, ("net",) * 5]
    trainer = Trainer(teams, weights=_mixture(len(names), 2, 0.1), networks=networks, device=device,
                      seed=1_500_000_000 + number * 50_000_000, **options)
    start = OLD_FUGITIVES[-1] if number == 1 else f"rival-{number - 1}"
    trainer.policy.load_state_dict(load_policy(folder / f"{start}.pt").state_dict())
    newest = {"them": NetworkPlayer(networks[names[-1]].policy, device, best=True)}

    def check():
        us = NetworkPlayer(trainer.policy, device, best=True)
        rate = escape_rate(us, ("them",) * 5, check_games, CHECK_SEED, newest)
        return f"escaping {names[-1]} in {rate:.0%} of games"
    _train(trainer, path, minutes, f"Mr. X {number}", check, trainer.rate)


def alternate(folder=RUNS, device="cpu", rounds=5, minutes=30, police_share=3, check_games=500, options=None):
    """The police train `police_share` times as long: they have five officers to learn for."""
    options = {"games": 1024, "steps": 64, "batch": 8192, "rate": 3e-4, "undecided": 0.005,
               **(options or {})}
    for number in range(1, rounds + 1):
        train_police(folder, number, device, minutes * police_share, check_games, options)
        train_fugitive(folder, number, device, minutes, check_games, options)


def final_exam(folder=RUNS, device="cpu", rounds=5, games=1000, bot_games=300):
    """Every trained side against every other, then both newest against the strongest bots."""
    def player(name):
        return NetworkPlayer(load_policy(folder / f"{name}.pt"), device, best=True)
    fugitives = {n: player(n) for n in (*OLD_FUGITIVES, *(f"rival-{r}" for r in range(1, rounds + 1)))}
    police = {f"police-{r}": player(f"police-{r}") for r in range(1, rounds + 1)}
    log("Escape rates, one row for each police team: " + ", ".join(fugitives))
    for name in police:
        rates = [escape_rate(f, (name,) * 5, games, EXAM_SEED, police) for f in fugitives.values()]
        log(f"  {name}: " + ", ".join(f"{rate:.0%}" for rate in rates))
    for name in list(police)[-2:]:
        for bot in ("search-light", "search-heavy"):
            caught = 1 - escape_rate(bot, (name,) * 5, bot_games, EXAM_SEED, police)
            log(f"Exam: {name} caught {bot} in {caught:.0%} of {bot_games} games")
    for name in list(fugitives)[-2:]:
        rate = escape_rate(fugitives[name], ("search-heavy",) * 5, bot_games, EXAM_SEED)
        log(f"Exam: {name} escaped search-heavy in {rate:.0%} of {bot_games} games")


def main():
    parser = argparse.ArgumentParser(prog="python -m train.rivals", description="Train both sides.")
    parser.add_argument("--device", default="xpu" if torch.xpu.is_available() else "cpu",
                        help="xpu is faster but needs about 5 GB of memory; cpu needs about 2 GB")
    parser.add_argument("--minutes", type=float, default=30, help="length of each Mr. X stage; the police get three times as long")
    args = parser.parse_args()
    device = args.device
    stay_awake()
    torch.set_num_threads(max(1, len(FAST_CPUS) // 2))
    log(f"Training both sides, on {device}")
    try:
        alternate(device=device, minutes=args.minutes)
        final_exam(device=device)
        log("Both sides are finished")
    except Exception as problem:
        log(f"Stopped by an error: {problem!r}")
        raise


if __name__ == "__main__":
    main()
