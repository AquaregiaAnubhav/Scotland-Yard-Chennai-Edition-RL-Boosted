"""Strategies by name. See bots.core for how each one thinks."""
from bots import core
from engine import FUGITIVE

_SEARCH = {"search-light": core.SEARCH_LIGHT, "search-medium": core.SEARCH_MEDIUM,
           "search-heavy": core.SEARCH_HEAVY}
POLICE_BOTS = {"random": core.RANDOM, "chaser": core.CHASER, "net": core.NET,
               "blocker": core.BLOCKER, **_SEARCH, "learned": None}
FUGITIVE_BOTS = {"random": core.RANDOM, "runner": core.RUNNER, "ghost": core.GHOST,
                 **_SEARCH, "learned": None, "learned-2": None}
# None marks a trained network, which plays through train.play.


def bot_number(name, side):
    """Look up a strategy, None for a trained network; `side` is "police" or "fugitive"."""
    known = POLICE_BOTS if side == "police" else FUGITIVE_BOTS
    if name not in known:
        raise ValueError(f"no {side} strategy called {name!r}; choose from {', '.join(known)}")
    return known[name]


def choose(game, name, rng):
    """The action the named strategy picks for whoever's turn it is."""
    side = "fugitive" if game.turn == FUGITIVE else "police"
    number = bot_number(name, side)
    if number is None:
        from train.play import best_move  # slow to import, so only when it is needed
        return best_move(game.state, side, name)
    return int(core.choose(game.state.copy(), number, rng))
