"""A fast copy of a slow police team.

Heavy tree search plays real games against Mr. X while its preferences are written down:
how often it tried each move before deciding. A network then learns to have the same
preferences, which makes it thousands of times quicker to play against.
"""
import time
from pathlib import Path

import numpy as np
import torch

from train import core
from train.games import Games
from train.model import Policy, batch_from, log_probabilities, take


class Officers:
    """Plays police moves with a network. `sharpness` above 1 favours its first choice more."""

    def __init__(self, policy, device="cpu", sharpness=2.0):
        self.policy, self.device, self.sharpness = policy.to(device).eval(), device, sharpness

    @torch.no_grad()
    def __call__(self, view, rngs):
        logits, _ = self.policy(batch_from(view, self.device))
        logits = logits[:len(view.actions)].cpu().numpy() * self.sharpness
        picks, _ = core.sample(logits, view.starts, rngs)
        return view.actions[picks]


class Recorder:
    """Heavy search police against a trained Mr. X, keeping every police decision."""

    def __init__(self, fugitive, seed, games=96, simulations=20_000, device="cpu"):
        self.fugitive, self.device = fugitive.to(device).eval(), device
        self.table = Games(games, [("search-heavy",) * 5], seed)
        self.simulations = simulations
        self.games = self.escapes = 0

    @torch.no_grad()
    def _fugitive_moves(self):
        view = self.table.observe()
        logits, _ = self.fugitive(batch_from(view, self.device))
        picks, _ = core.sample(logits[:len(view.actions)].cpu().numpy(), view.starts,
                               self.table.rngs)
        return view.actions[picks]

    def police_turns(self):
        """Search and play every officer's move in this round."""
        states, tried, used = core.record_police(self.table.states, self.table.rngs,
                                                 self.simulations)
        return states[used], tried[used] / tried[used].sum(1, keepdims=True)

    def run(self, path, rounds=None, seconds=None):
        """Record for a number of rounds or seconds, then save one file."""
        kept, start = [], time.monotonic()
        while (len(kept) < rounds if rounds else time.monotonic() - start < seconds):
            self.table.apply(self._fugitive_moves())
            kept.append(self.police_turns())
            reward, done, _ = self.table.finish()
            self.games += int(done.sum())
            self.escapes += int((reward == 1).sum())
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with open(part, "wb") as f:
            np.savez_compressed(f, states=np.concatenate([k[0] for k in kept]),
                                shares=np.concatenate([k[1] for k in kept]).astype(np.float16),
                                games=self.games, escapes=self.escapes)
        part.replace(path)


def load_records(paths):
    files = [np.load(p) for p in paths]
    shares = np.concatenate([f["shares"] for f in files]).astype(np.float32)
    return (np.concatenate([f["states"] for f in files]),
            shares / shares.sum(1, keepdims=True))


def _loss(policy, view, shares, device):
    """How far the network's preferences are from the search's, and how often both agree."""
    batch = batch_from(view, device)
    logits, _ = policy(batch)
    logp, _ = log_probabilities(logits, batch)
    counts = np.diff(view.starts)
    wanted = np.zeros(len(batch.owner), dtype=np.float32)
    wanted[:batch.real] = shares[np.arange(shares.shape[1]) < counts[:, None]]
    loss = -(torch.from_numpy(wanted).to(device) * logp).sum() / len(counts)
    return loss, logits


@torch.no_grad()
def _judge(policy, view, shares, device, batch=4096):
    policy.eval()
    total = agreed = 0.0
    n = len(shares)
    for at in range(0, n, batch):
        rows = np.arange(at, min(at + batch, n))
        part = take(view, rows)
        loss, logits = _loss(policy, part, shares[rows], device)
        total += loss.item() * len(rows)
        logits = logits.cpu().numpy()
        for i, row in enumerate(rows):
            a, b = part.starts[i], part.starts[i + 1]
            agreed += logits[a:b].argmax() == shares[row].argmax()
    return {"loss": float(total / n), "agreement": float(agreed / n)}


def fit(paths, epochs=12, batch=2048, device="xpu", start=None, rate=1e-3, report=lambda text: None):
    """Learn from recordings. The newest tenth of every file is only used for judging."""
    kept, held = [], []
    for path in paths:
        states, shares = load_records([path])
        cut = len(states) - len(states) // 10
        kept.append((states[:cut], shares[:cut]))
        held.append((states[cut:], shares[cut:]))
    (view, shares), (test_view, test_shares) = (
        (core.observe(np.concatenate([s for s, _ in part])), np.concatenate([p for _, p in part]))
        for part in (kept, held))
    policy = Policy().to(device)
    if start is not None:
        policy.load_state_dict(start)
    before = _judge(policy, test_view, test_shares, device)
    optimiser = torch.optim.AdamW(policy.parameters(), lr=rate, weight_decay=0.01)
    steps = epochs * max(1, len(shares) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=steps + 1)
    shuffle = np.random.default_rng(0)
    best, best_state = before, {k: v.clone() for k, v in policy.state_dict().items()}
    for epoch in range(epochs):
        policy.train()
        order = shuffle.permutation(len(shares))
        for at in range(0, max(1, len(shares) // batch) * batch, batch):
            rows = order[at:at + batch]
            loss, _ = _loss(policy, take(view, rows), shares[rows], device)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        now = _judge(policy, test_view, test_shares, device)
        report(f"pass {epoch + 1} of {epochs}: loss {now['loss']:.3f}, "
               f"same first choice {now['agreement']:.0%}")
        if now["loss"] < best["loss"]:
            best, best_state = now, {k: v.clone() for k, v in policy.state_dict().items()}
    policy.load_state_dict(best_state)
    return policy, before, best
