"""Strategies by name. See bots.core for how each one thinks."""
from bots import core
from engine import FUGITIVE

LEARNED = "learned"
_SEARCH = {"search-light": core.SEARCH_LIGHT, "search-medium": core.SEARCH_MEDIUM,
           "search-heavy": core.SEARCH_HEAVY}
POLICE_BOTS = {"random": core.RANDOM, "chaser": core.CHASER, "net": core.NET,
               "blocker": core.BLOCKER, **_SEARCH}
FUGITIVE_BOTS = {"random": core.RANDOM, "runner": core.RUNNER, "ghost": core.GHOST,
                 **_SEARCH, LEARNED: None}  # plays through train.play


def bot_number(name, side):
    """Look up a strategy; `side` is "police" or "fugitive"."""
    known = POLICE_BOTS if side == "police" else FUGITIVE_BOTS
    if name not in known:
        raise ValueError(f"no {side} strategy called {name!r}; choose from {', '.join(known)}")
    return known[name]


def choose(game, name, rng):
    """The action the named strategy picks for whoever's turn it is."""
    side = "fugitive" if game.turn == FUGITIVE else "police"
    if name == LEARNED and side == "fugitive":
        from train.play import best_moves  # slow to import, so only when he is needed
        return int(best_moves(game.state[None])[0])
    return int(core.choose(game.state.copy(), bot_number(name, side), rng))
