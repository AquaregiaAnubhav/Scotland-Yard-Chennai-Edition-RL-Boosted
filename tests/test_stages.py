"""The whole training run in miniature: every stage hands over to the next, and restarts."""
import torch

from train import stages


def test_a_tiny_run_completes_and_a_restart_repeats_nothing(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(stages, "RUNS", tmp_path)
    plan = dict(folder=tmp_path, device="cpu", first_games=100, games=(100, 100),
                minutes=(0.05, 0.05), papers=(("search-light", 6),),
                trainer=dict(games=64, steps=8, batch=256),
                recorder=dict(part_seconds=1.5, games=12, simulations=50),
                fitting=dict(epochs=1, batch=32))
    stages.everything(**plan)
    log = (tmp_path / "log.txt").read_text()
    assert "Recording 2" in log and "Imitation 2" in log and "Exam against search-light" in log
    files = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir() if p.suffix != ".txt"}
    assert {"mr-x-0.pt", "mr-x-1.pt", "mr-x-2.pt", "officers-1.pt", "officers-2.pt"} <= set(files)
    stages.everything(**plan)
    assert files == {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir() if p.suffix != ".txt"}
