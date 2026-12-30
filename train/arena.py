"""How often a fugitive escapes a police team, with bots or networks on either side."""
import numpy as np

from bots import bot_number
from engine.core import FUGITIVE_WINS, ONGOING, WINNER
from train import core
from train.games import Games


def escape_rate(fugitive, team, games, seed, networks=None):
    """`fugitive` is a bot name or a NetworkPlayer. Each game from `seed` on is played once."""
    table = Games(games, [team], seed, networks=networks)
    bot = np.array([bot_number(fugitive, "fugitive") if isinstance(fugitive, str) else -1])
    escaped = 0
    while len(table.states):
        while True:
            rows = np.flatnonzero(core.run_fugitives(table.states, table.rngs, table.team, bot))
            if not len(rows):
                break
            table._network_moves(rows, fugitive)
        table.run_police()
        winner = table.states[:, WINNER]
        escaped += int((winner == FUGITIVE_WINS).sum())
        table.keep(np.flatnonzero(winner == ONGOING))
    return escaped / games
