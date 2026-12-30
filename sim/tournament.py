"""Every police strategy against every Mr. X, saved as it goes so it can be resumed."""
import json
from pathlib import Path

from bots import FUGITIVE_BOTS, POLICE_BOTS
from engine.jit import ROOT, source_digest
from sim import simulate

RESULTS = ROOT / "results" / "tournament.json"
SEED = 1_000_000  # away from the seeds people watch and tests use


def games_for(police, fugitive):
    """Fewer games for slower pairings."""
    for strength, games in (("search-heavy", 100), ("search-medium", 200), ("search-light", 600)):
        if strength in (police, fugitive):
            return games
    return 20_000


def load(path=RESULTS, current_only=False):
    """{police: {fugitive: {"games", "police" wins}}}, or {} if there are none.

    `current_only` ignores results that were played by a different version of the code.
    """
    path = Path(path)
    if not path.exists():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    if current_only and saved["code"] != _code():
        return {}
    return saved["results"]


def run(path=RESULTS, police=tuple(POLICE_BOTS), fugitives=tuple(FUGITIVE_BOTS), games=games_for,
        on_pair=lambda police, fugitive, result: None, keep_older=False):
    """Play what is missing. `keep_older` accepts saved results from earlier versions of the code."""
    path = Path(path)
    results = load(path, current_only=not keep_older)
    for p in police:
        for f in fugitives:
            if f in results.get(p, {}):
                continue
            result = simulate(games(p, f), p, f, SEED)
            results.setdefault(p, {})[f] = {"games": result.games, "police": result.police_wins}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"code": _code(), "results": results}, indent=1) + "\n",
                            encoding="utf-8")
            on_pair(p, f, result)
    return results


def toughest(results):
    """The police team with the best worst case, and the Mr. X that tests it most."""
    def rate(p, f):
        return results[p][f]["police"] / results[p][f]["games"]
    worst = {p: min(results[p], key=lambda f: rate(p, f)) for p in results}
    best = max(worst, key=lambda p: rate(p, worst[p]))
    return best, worst[best]


def _code():
    return source_digest(ROOT, only=("board", "engine", "bots"))
