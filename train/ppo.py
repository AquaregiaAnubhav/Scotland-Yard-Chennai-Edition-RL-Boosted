"""Proximal policy optimisation for either side. The only reward is winning or losing."""
import time
from pathlib import Path

import numpy as np
import torch

from train import core
from train.games import Games
from train.model import Policy, batch_from, join, log_probabilities, take


class Trainer:
    def __init__(self, teams=None, seed=0, weights=None, table=None, games=2048, steps=32, batch=8192, epochs=3,
                 device="cpu", rate=1e-3, clip=0.2, undecided=0.01, trace=0.95, networks=None):
        self.device, self.networks = torch.device(device), networks
        self.policy = Policy().to(self.device)
        self.games = table or Games(games, teams, seed, weights, networks)
        self.steps, self.batch, self.epochs = steps, batch, epochs
        self.clip, self.undecided, self.trace = clip, undecided, trace
        self.optimiser = torch.optim.Adam(self.policy.parameters(), lr=rate, eps=1e-5)
        self.rate = rate
        self.shuffle = np.random.default_rng(seed)
        self.games_played = self.decisions = 0
        self.minutes = 0.0  # training time, for stages limited by the clock

    # --- playing ---------------------------------------------------------

    @torch.no_grad()
    def think(self, view):
        """Scores for every move offered, and the expected results."""
        logits, value = self.policy(batch_from(view, self.device))
        return logits[:len(view.actions)].cpu().numpy(), value.cpu().numpy()

    def _collect(self):
        views, picks, chances, values, rewards, dones = [], [], [], [], [], []
        wins = np.zeros(len(self.games.teams))
        ended = np.zeros(len(self.games.teams))
        for _ in range(self.steps):
            view = self.games.observe()
            logits, value = self.think(view)
            pick, chance = core.sample(logits, view.starts, self.games.rngs)
            reward, done, team = self.games.step(view.actions[pick])
            for column, item in zip((views, picks, chances, values, rewards, dones),
                                    (view, pick - view.starts[:-1], chance, value, reward, done)):
                column.append(item)
            ended += np.bincount(team[done == 1], minlength=len(ended))
            wins += np.bincount(team[reward == 1], minlength=len(wins))
        _, last = self.think(self.games.observe())
        value = np.stack(values)
        gain = core.advantages(np.stack(rewards), np.stack(dones), value, last, self.trace)
        self.games_played += int(ended.sum())
        self.decisions += value.size
        data = (np.concatenate(picks), np.concatenate(chances), gain.ravel(),
                (gain + value).ravel())
        return join(views), data, wins, ended

    # --- learning --------------------------------------------------------

    def _learn(self, view, data):
        n = len(data[0])
        for _ in range(self.epochs):
            order = self.shuffle.permutation(n)
            for at in range(0, n - self.batch + 1, self.batch):
                rows = order[at:at + self.batch]
                batch = batch_from(take(view, rows), self.device)
                pick, old, gain, goal = (torch.from_numpy(x[rows]).to(self.device) for x in data)
                logits, value = self.policy(batch)
                logp, entropy = log_probabilities(logits, batch)
                ratio = (logp[batch.starts[:-1] + pick] - old).exp()
                gain = (gain - gain.mean()) / (gain.std() + 1e-6)
                policy_loss = -torch.min(ratio * gain,
                                         ratio.clamp(1 - self.clip, 1 + self.clip) * gain).mean()
                loss = (policy_loss + 0.5 * (value - goal).square().mean()
                        - self.undecided * entropy.mean())
                self.optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimiser.step()

    def iterate(self):
        """Play a stretch of every game, then learn from it. Returns a short report."""
        start = time.perf_counter()
        view, data, wins, ended = self._collect()
        middle = time.perf_counter()
        self._learn(view, data)
        end = time.perf_counter()
        return {"wins": wins, "games": ended, "play_seconds": middle - start,
                "learn_seconds": end - middle, "decisions": len(data[0]),
                "moves_offered": len(view.actions)}

    # --- judging ---------------------------------------------------------

    def evaluate(self, team, games, seed, best_move=False):
        """Mr. X's win rate over the first `games` games from `seed` against one team."""
        table = Games(games, [team], seed, networks=self.networks)
        wins, left = 0, games
        while left:
            view = table.observe()
            logits, _ = self.think(view)
            pick, _ = core.sample(logits * (1e4 if best_move else 1), view.starts, table.rngs)
            reward, done, _ = table.step(view.actions[pick])
            wins += int((reward == 1).sum())
            table.keep(np.flatnonzero(done == 0))
            left -= int(done.sum())
        return wins / games

    # --- saving ----------------------------------------------------------

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        torch.save({"policy": self.policy.state_dict(), "optimiser": self.optimiser.state_dict(),
                    "games": self.games.snapshot(), "shuffle": self.shuffle.bit_generator.state,
                    "games_played": self.games_played, "decisions": self.decisions,
                    "minutes": self.minutes}, part)
        part.replace(path)  # a crash while saving cannot spoil the last good file

    def load(self, path):
        saved = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(saved["policy"])
        self.optimiser.load_state_dict(saved["optimiser"])
        self.games.restore(saved["games"])
        self.shuffle.bit_generator.state = saved["shuffle"]
        self.games_played, self.decisions = saved["games_played"], saved["decisions"]
        self.minutes = saved.get("minutes", 0.0)
