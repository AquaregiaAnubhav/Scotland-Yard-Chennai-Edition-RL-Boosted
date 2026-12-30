"""One watched game: every position so far, described for the page."""
from bots import FUGITIVE_BOTS, POLICE_BOTS, bot_number, choose
from engine import FUGITIVE, FUGITIVE_WINS, ONGOING, PASS, REVEAL_ROUNDS, decode, new_game, play
from engine.rng import seeded
from sim import line_up


def _explainer():
    from train.explain import explain  # needs PyTorch, and is slow to import
    return explain


__all__ = ["FUGITIVE_BOTS", "POLICE_BOTS", "Match"]


class Match:
    """Plays the same game as simulation seed `seed`, one move at a time."""

    def __init__(self, police, fugitive, seed, start=None):
        self.police = line_up(police)
        self.fugitive = fugitive
        bot_number(fugitive, "fugitive")
        self._games = [start or new_game(seed)]
        self._moves = [None]
        self._rng = seeded(seed, stream=1)
        self._thoughts = {}

    def _advance(self):
        game = self._games[-1]
        bot = self.fugitive if game.turn == FUGITIVE else self.police[game.turn - 1]
        chosen = choose(game, bot, self._rng)
        self._moves.append(chosen)
        self._games.append(play(game, chosen))

    def frame(self, index, show):
        """Position number `index`, playing one more move if it is the next one.

        With `show` off, the fugitive's station appears nowhere until the game is over.
        """
        if index == len(self._games) and self._games[-1].winner == ONGOING:
            self._advance()
        if not 0 <= index < len(self._games):
            raise IndexError(index)
        game = self._games[index]
        over = game.winner != ONGOING
        visible = show or over
        return {
            "index": index,
            "over": over,
            "winner": self._winner(game) if over else None,
            "ending": self._ending(game) if over else None,
            "round": game.round,
            "turn": game.turn,
            "positions": [game.positions[0] if visible else None, *game.positions[1:]],
            "tickets": {"fugitive": list(game.fugitive_tickets.values()),
                        "police": [list(t.values()) for t in game.police_tickets]},
            "log": self._log(index),
            "possible": sorted(game.possible),
            "lastSeen": game.last_seen,
            "move": self._move(index, visible),
            "trail": self._stops(index) if visible else None,
            "why": self._why(index) if visible else None,
        }

    def _why(self, index):
        """What the trained Mr. X thought of the latest fugitive move, and how his chances ran."""
        moves = [i for i in range(1, index + 1) if self._games[i - 1].turn == FUGITIVE]
        try:
            for i in moves:
                if i not in self._thoughts:
                    self._thoughts[i] = _explainer()(self._games[i - 1], self.police, self.fugitive,
                                                         self._moves[i])
        except (ImportError, FileNotFoundError):  # PyTorch or the model is not installed
            return None
        if not moves:
            return None
        return {**self._thoughts[moves[-1]],
                "chances": [[self._thoughts[i]["round"], self._thoughts[i]["chance"], i]
                            for i in moves]}

    def _stops(self, index):
        """The fugitive's start, then where each of its moves ended."""
        stops = [self._games[0].positions[0]]
        stops += [self._games[i].positions[0] for i in range(1, index + 1)
                  if self._games[i - 1].turn == FUGITIVE]
        return stops

    def _log(self, index):
        first_round = self._games[0].round
        stops = self._stops(index)
        return [{"ticket": ticket, "double": double,
                 "seen": stops[number - first_round] if number in REVEAL_ROUNDS else None}
                for number, (ticket, double) in enumerate(self._games[index].log, start=1)]

    def _move(self, index, visible):
        if index == 0:
            return None
        player = self._games[index - 1].turn
        if self._moves[index] == PASS:
            return {"player": player, "pass": True}
        station, ticket, double = decode(self._moves[index])
        known = visible or player != FUGITIVE
        return {"player": player, "pass": False, "ticket": ticket, "double": double,
                "from": self._games[index - 1].positions[player] if known else None,
                "to": station if known else None}

    @staticmethod
    def _winner(game):
        return "fugitive" if game.winner == FUGITIVE_WINS else "police"

    @staticmethod
    def _ending(game):
        if game.winner == FUGITIVE_WINS:
            return "survived" if game.round == 24 else "police stuck"
        return "captured" if game.positions[0] in game.positions[1:] else "trapped"
