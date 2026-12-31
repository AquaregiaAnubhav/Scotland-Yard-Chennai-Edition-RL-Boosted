"""One game, watched or played: every position so far, described for the page."""
from bots import FUGITIVE_BOTS, POLICE_BOTS, bot_number, choose
from engine import FUGITIVE, FUGITIVE_WINS, ONGOING, PASS, REVEAL_ROUNDS, decode, legal_actions, new_game, play
from engine.rng import seeded
from sim import line_up


def _explainer():
    from train.explain import explain  # needs PyTorch, and is slow to import
    return explain


def _officer_explainer():
    from train.explain import explain_officer
    return explain_officer


__all__ = ["FUGITIVE_BOTS", "POLICE_BOTS", "YOU", "Match", "NotYourMove"]

YOU = "you"  # marks a player whose moves come from a person


class NotYourMove(Exception):
    pass


class Match:
    """Plays the same game as simulation seed `seed`, one move at a time.

    Anyone called "you" is played by a person through move(). If that person is an officer,
    the fugitive stays hidden until the game is over, whatever the page asks for.
    """

    def __init__(self, police, fugitive, seed, start=None):
        line_up(["random" if name == YOU else name for name in police]
                if isinstance(police, list) else police)
        self.police = [police] * 5 if isinstance(police, str) else list(police)
        self.fugitive = fugitive
        if fugitive != YOU:
            bot_number(fugitive, "fugitive")
        self._people = {i for i, name in enumerate((fugitive, *self.police)) if name == YOU}
        if FUGITIVE in self._people and len(self._people) > 1:
            raise ValueError("choose one side to play, not both")
        self._games = [start or new_game(seed)]
        self._moves = [None]
        self._rng = seeded(seed, stream=1)
        self._thoughts = {}

    def _advance(self):
        game = self._games[-1]
        if game.turn in self._people:
            raise NotYourMove("It is your turn to move.")
        bot = self.fugitive if game.turn == FUGITIVE else self.police[game.turn - 1]
        chosen = choose(game, bot, self._rng)
        self._moves.append(chosen)
        self._games.append(play(game, chosen))

    def _your_turn(self, index):
        if not 0 <= index < len(self._games):
            raise IndexError(index)
        game = self._games[index]
        if game.winner != ONGOING or game.turn not in self._people:
            raise NotYourMove("It is not your turn at this point in the game.")
        return game

    def move(self, index, chosen):
        """Play a person's move from position `index`, dropping anything played after it."""
        after = play(self._your_turn(index), chosen)
        del self._games[index + 1:], self._moves[index + 1:]
        self._thoughts = {i: t for i, t in self._thoughts.items() if i <= index}
        self._games.append(after)
        self._moves.append(chosen)

    def hint(self, index):
        """What the trained player would do on this turn."""
        return self._advice(self._your_turn(index), None) or {"options": []}

    def _advice(self, game, played):
        try:
            if game.turn == FUGITIVE:
                police = [name if name != YOU else "learned" for name in self.police]
                return {"player": FUGITIVE, **_explainer()(game, police, self.fugitive, played)}
            return _officer_explainer()(game, played)
        except (ImportError, FileNotFoundError):  # PyTorch or a model is not installed
            return None

    def _coach(self, index):
        """The trained player's view of the person's latest move, or None."""
        for i in range(index, 0, -1):
            if self._games[i - 1].turn in self._people:
                if self._moves[i] == PASS:
                    return None
                return self._advice(self._games[i - 1], self._moves[i])
        return None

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
        secret = (bool(self._people - {FUGITIVE}) and self._games[-1].winner == ONGOING)
        visible = over or FUGITIVE in self._people or (show and not secret)
        your_turn = not over and game.turn in self._people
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
            "secret": secret,
            "yourTurn": your_turn,
            "recorded": index < len(self._games) - 1,
            "choices": self._choices(game) if your_turn else None,
            "coach": self._coach(index),
        }

    @staticmethod
    def _choices(game):
        choices = []
        for a in legal_actions(game):
            station, ticket, double = decode(a) or (None, None, False)
            choices.append({"action": a, "station": station, "ticket": ticket, "double": double})
        return choices

    def _why(self, index):
        """What the trained Mr. X thought of the latest fugitive move, and how his chances ran."""
        moves = [i for i in range(1, index + 1) if self._games[i - 1].turn == FUGITIVE]
        for i in moves:
            if i not in self._thoughts:
                thought = self._advice(self._games[i - 1], self._moves[i])
                if thought is None:
                    return None
                self._thoughts[i] = thought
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
