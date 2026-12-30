"""A readable, checked way to use the compiled rules in engine.core."""
from dataclasses import dataclass

import numpy as np

from engine import core
from engine.core import BLACK, BUS, DOUBLE, PASS, TAXI, UNDERGROUND
from engine.rng import seeded

_POLICE_KINDS = (TAXI, BUS, UNDERGROUND)
_FUGITIVE_KINDS = (TAXI, BUS, UNDERGROUND, BLACK, DOUBLE)


@dataclass(frozen=True, eq=False)
class Game:
    """One moment in a game. play() returns a new Game and leaves this one alone."""
    state: np.ndarray

    @property
    def positions(self):
        """Stations of the fugitive, then officers 1 to 5."""
        return tuple(self.state[core.POS:core.POS + 6].tolist())

    @property
    def turn(self):
        return int(self.state[core.TURN])

    @property
    def round(self):
        """How many moves the fugitive has made."""
        return int(self.state[core.ROUND])

    @property
    def winner(self):
        return int(self.state[core.WINNER])

    @property
    def fugitive_tickets(self):
        return {k: int(self.state[core.FUGITIVE_TICKETS + k]) for k in _FUGITIVE_KINDS}

    @property
    def police_tickets(self):
        return [{k: int(self.state[core.POLICE_TICKETS + officer * 3 + k]) for k in _POLICE_KINDS}
                for officer in range(core.OFFICERS)]

    @property
    def last_seen(self):
        """(station, round) of the latest reveal, or None."""
        station = int(self.state[core.LAST_SEEN])
        return (station, int(self.state[core.LAST_SEEN_ROUND])) if station else None

    @property
    def log(self):
        """(ticket, started a double move) for each round so far."""
        tickets = self.state[core.LOG:core.LOG + self.round].tolist()
        doubles = self.state[core.LOG_DOUBLE:core.LOG_DOUBLE + self.round].tolist()
        return [(t, bool(d)) for t, d in zip(tickets, doubles)]

    @property
    def possible(self):
        """Every station the fugitive could be on, judging by public information."""
        return set(np.flatnonzero(self.state[core.POSSIBLE:]).tolist())


def new_game(seed):
    return Game(core.deal(seeded(seed)))


def action(station, ticket, double=False):
    return int(core.encode(station, ticket, int(double)))


def decode(a):
    """(station, ticket, starts a double move), or None for a pass."""
    return None if a == PASS else (a // 8 + 1, (a % 8) // 2, bool(a % 2))


def legal_actions(game):
    out = np.empty(core.MAX_LEGAL, dtype=np.int16)
    return out[:core.legal(game.state, out)].tolist()


def play(game, a):
    if a not in legal_actions(game):
        raise ValueError(f"illegal action {a} {decode(a)} on turn {game.turn}")
    state = game.state.copy()
    core.apply(state, a)
    return Game(state)


def police_view(game):
    """The same game with the fugitive's station blanked out.

    Police strategies are only ever given this. Reveals still reach them through
    `last_seen` and `possible`.
    """
    state = game.state.copy()
    state[core.POS] = 0
    return Game(state)


def game_from(fugitive, police, *, turn=core.FUGITIVE, round=0, possible=None,
              fugitive_tickets=None, police_tickets=None, start=None):
    """Set up a chosen position. Tickets not mentioned keep their starting counts.

    With `start`, everything not mentioned, including the log, comes from that game.
    """
    state = start.state.copy() if start else new_game(0).state
    state[core.POS:core.POS + 6] = (fugitive, *police)
    state[core.TURN], state[core.ROUND] = turn, round
    for kind, count in (fugitive_tickets or {}).items():
        state[core.FUGITIVE_TICKETS + kind] = count
    for officer, tickets in enumerate(police_tickets or []):
        for kind, count in tickets.items():
            state[core.POLICE_TICKETS + officer * 3 + kind] = count
    state[core.POSSIBLE:] = 0
    state[core.POSSIBLE + np.array(sorted(possible or {fugitive}))] = 1
    return Game(state)
