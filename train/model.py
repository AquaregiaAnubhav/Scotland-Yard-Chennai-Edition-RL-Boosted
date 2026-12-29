"""The network: reads a position, scores each legal move and estimates the result."""
from collections import namedtuple

import numpy as np
import torch
from torch import nn

from board import STATIONS
from train.core import FEATURES, NUMBERS, STATION_INPUTS

PAD = 4096  # move rows are rounded up to this, so the graphics chip sees few different sizes

# `owner` says which position each move row belongs to. Rows from `real` on are padding.
Batch = namedtuple("Batch", "stations possible numbers starts owner target features real")


def batch_from(view, device="cpu"):
    """Turn a View of n positions into tensors."""
    n, real = len(view.stations), len(view.actions)
    rows = -(-real // PAD) * PAD
    owner = np.full(rows, n, dtype=np.int64)
    owner[:real] = np.repeat(np.arange(n), np.diff(view.starts))
    target = np.zeros(rows, dtype=np.int64)
    target[:real] = view.actions.astype(np.int64) // 8 + 1
    target[target > STATIONS] = 0  # a pass goes nowhere
    features = np.zeros((rows, FEATURES), dtype=np.float32)
    features[:real] = view.features
    tensors = [torch.from_numpy(x).to(device)
               for x in (view.stations, view.possible, view.numbers, view.starts, owner, target,
                         features)]
    return Batch(*tensors, real)


def take(view, rows):
    """The View holding only the chosen positions."""
    counts = np.diff(view.starts)[rows]
    starts = np.concatenate([[0], np.cumsum(counts)])
    moves = np.repeat(view.starts[:-1][rows] - starts[:-1], counts) + np.arange(starts[-1])
    return type(view)(view.stations[rows], view.possible[rows], view.numbers[rows], starts,
                      view.actions[moves], view.features[moves])


def join(views):
    """One View holding several, in order."""
    offsets = np.cumsum([0] + [len(v.actions) for v in views[:-1]])
    starts = np.concatenate([v.starts[:-1] + o for v, o in zip(views, offsets)]
                            + [[sum(len(v.actions) for v in views)]])
    columns = [np.concatenate(c) for c in zip(*views)]
    return type(views[0])(*columns[:3], starts, *columns[4:])


def log_probabilities(logits, batch):
    """Log chance of every move row, and how undecided each position is (entropy)."""
    n = len(batch.stations)
    logits = logits.masked_fill(batch.owner == n, 0.0)
    top = torch.full((n + 1,), -1e9, device=logits.device).scatter_reduce(
        0, batch.owner, logits.detach(), "amax")
    weights = (logits - top[batch.owner]).exp()
    total = torch.zeros(n + 1, device=logits.device).index_add(0, batch.owner, weights)
    logp = logits - top[batch.owner] - total.log()[batch.owner]
    entropy = torch.zeros(n + 1, device=logits.device).index_add(0, batch.owner, -logp.exp() * logp)
    return logp, entropy[:n]


class Policy(nn.Module):
    def __init__(self, width=512, station_size=64):
        super().__init__()
        self.place = nn.Embedding(STATIONS + 1, station_size)
        self.trunk = nn.Sequential(
            nn.Linear(station_size * (STATION_INPUTS + 1) + NUMBERS, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.context = nn.Linear(width, 128)
        self.score = nn.Sequential(nn.Linear(128 + station_size + FEATURES, 128), nn.ReLU(),
                                   nn.Linear(128, 1))
        self.value = nn.Linear(width, 1)
        nn.init.normal_(self.place.weight, std=0.3)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)
        self.score[-1].weight.data.mul_(0.1)

    def forward(self, batch):
        """A score for every move row, and the expected result from -1 to 1."""
        spread = batch.possible @ self.place.weight[1:]
        spread = spread / batch.possible.sum(1, keepdim=True).clamp(min=1)
        x = self.trunk(torch.cat([self.place(batch.stations).flatten(1), spread, batch.numbers], 1))
        context = torch.cat([self.context(x), x.new_zeros(1, 128)])  # last row is for padding
        moves = torch.cat([context[batch.owner], self.place(batch.target), batch.features], 1)
        return self.score(moves).squeeze(1), torch.tanh(self.value(x)).squeeze(1)
