"""Which browser the viewer opens in."""
import webbrowser

from viewer import browser


def test_brave_is_used_when_installed(tmp_path, monkeypatch):
    brave = tmp_path / "brave.exe"
    brave.touch()
    started = []
    monkeypatch.setattr(browser, "BRAVE_PLACES", [tmp_path / "missing.exe", brave])
    monkeypatch.setattr(browser.subprocess, "Popen", lambda command, **_: started.append(command))
    browser.open_page("http://127.0.0.1:1")
    assert started == [[str(brave), "http://127.0.0.1:1"]]


def test_the_usual_browser_is_used_otherwise(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(browser, "BRAVE_PLACES", [tmp_path / "missing.exe"])
    monkeypatch.setattr(webbrowser, "open", opened.append)
    browser.open_page("http://127.0.0.1:1")
    assert opened == ["http://127.0.0.1:1"]
