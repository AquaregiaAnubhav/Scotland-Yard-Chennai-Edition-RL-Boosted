"""Command line: python -m sim --games 1000 --police net --fugitive ghost"""
import argparse
import time

from bots import FUGITIVE_BOTS, POLICE_BOTS
from sim import margin, simulate


def _line(label, wins, games):
    low, high = margin(wins, games)
    return f"{label:<13}{wins:>8,}  {wins / games:6.1%}  (likely {low:.1%} to {high:.1%})"


def _report(result, seconds):
    print(f"{result.games:,} games in {seconds:.2f} s")
    print(_line("Police won", result.police_wins, result.games))
    print(_line("Fugitive won", result.fugitive_wins, result.games))
    if result.average_capture_round is not None:
        print(f"Average round of a police win: {result.average_capture_round:.1f}")
    print("How games ended: " + ", ".join(f"{k} {v:,}" for k, v in result.endings.items() if v))


def _table(games, seed):
    print(f"Fugitive win rate, {games:,} games per pairing\n")
    print(f"{'police':<10}" + "".join(f"{f:>10}" for f in FUGITIVE_BOTS))
    for police in POLICE_BOTS:
        rates = [simulate(games, police, f, seed).fugitive_wins / games for f in FUGITIVE_BOTS]
        print(f"{police:<10}" + "".join(f"{rate:>10.1%}" for rate in rates))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sim", description="Simulate many games.")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--police", default="net",
                        help=f"one strategy, or five separated by commas: {', '.join(POLICE_BOTS)}")
    parser.add_argument("--fugitive", default="ghost", help=", ".join(FUGITIVE_BOTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--table", action="store_true", help="play every pairing")
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games must be at least 1")
    if args.table:
        return _table(args.games, args.seed)
    team = args.police.split(",")
    start = time.perf_counter()
    try:
        result = simulate(args.games, team[0] if len(team) == 1 else team, args.fugitive, args.seed)
    except ValueError as problem:
        parser.error(str(problem))
    _report(result, time.perf_counter() - start)


if __name__ == "__main__":
    main()
