"""The timed training stage, in miniature."""
import torch

from train import stages


def test_training_against_real_search_stops_on_time_and_carries_on(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(stages, "RUNS", tmp_path)
    small = dict(games=16, steps=4, batch=64)
    stages.simple(tmp_path, 50, device="cpu", **small)
    stages.against_search(tmp_path, 0.02, **small)
    first = torch.load(tmp_path / "mr-x-search.pt", weights_only=False)
    assert first["minutes"] >= 0.02 and first["decisions"] > 0
    stages.against_search(tmp_path, 0.06, **small)
    second = torch.load(tmp_path / "mr-x-search.pt", weights_only=False)
    assert second["minutes"] >= 0.06 and second["decisions"] > first["decisions"]
