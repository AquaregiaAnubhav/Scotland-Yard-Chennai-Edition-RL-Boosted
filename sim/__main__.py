"""Command line: python -m sim --games 1000 --police net --fugitive ghost"""
import argparse
import time

from bots import FUGITIVE_BOTS, POLICE_BOTS
from sim import margin, simulate, tournament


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
    """The quick bots only. The tournament covers the slower ones."""
    police = [p for p in POLICE_BOTS if not p.startswith("search")]
    fugitives = [f for f in FUGITIVE_BOTS if not f.startswith("search")]
    print(f"{games:,} games per pairing")
    _print_rates({p: {f: {"games": games, "police": simulate(games, p, f, seed).police_wins}
                      for f in fugitives} for p in police})


def _print_rates(results):
    columns = list(next(iter(results.values())))
    print("\nHow often Mr. X escapes\n")
    print(f"{'police':<15}" + "".join(f"{f:>15}" for f in columns))
    for police, row in results.items():
        rates = (1 - r["police"] / r["games"] for r in row.values())
        print(f"{police:<15}" + "".join(f"{rate:>15.1%}" for rate in rates))


def _tournament(keep_older):
    start = time.perf_counter()

    def report(police, fugitive, result):
        print(f"{time.perf_counter() - start:7.0f} s  {police} against {fugitive}: police won "
              f"{result.police_wins:,} of {result.games:,}", flush=True)
    results = tournament.run(on_pair=report, keep_older=keep_older)
    _print_rates(results)
    best, rival = tournament.toughest(results)
    print(f"\nToughest police: {best}. Their hardest opponent is {rival}.")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sim", description="Simulate many games.")
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--police", default="net",
                        help=f"one strategy, or five separated by commas: {', '.join(POLICE_BOTS)}")
    parser.add_argument("--fugitive", default="ghost", help=", ".join(FUGITIVE_BOTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--table", action="store_true", help="compare the quick strategies")
    parser.add_argument("--tournament", action="store_true",
                        help="play every pairing and save the results (slow, can be resumed)")
    parser.add_argument("--keep-older", action="store_true",
                        help="with --tournament: keep results from earlier versions of the code")
    args = parser.parse_args(argv)
    if args.games < 1:
        parser.error("--games must be at least 1")
    if args.tournament:
        return _tournament(args.keep_older)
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
