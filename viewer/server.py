"""A small web server for the viewer. It only listens to this computer."""
import json
import re
import secrets
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from board import (CONNECTIONS, MAP_HEIGHT, MAP_POSITIONS, MAP_WIDTH, TRANSPORT_NAMES)
from engine import FUGITIVE_WINS, POLICE_WIN, REVEAL_ROUNDS
from sim import margin, simulate
from viewer.match import FUGITIVE_BOTS, POLICE_BOTS, Match

_STATIC = Path(__file__).with_name("static")
_FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
_FRAME = re.compile(r"/api/games/(\d+)/frames/(\d+)")
_LOCAL_NAMES = {"127.0.0.1", "localhost"}
MAX_SIMULATED = 1_000_000
MAX_SEED = 2**31 - 1
MAX_BODY = 10_000
KEPT_GAMES = 50

BOARD = {
    "width": MAP_WIDTH, "height": MAP_HEIGHT,
    "stations": [[s, x, y] for s, (x, y) in MAP_POSITIONS.items()],
    "links": [[a, b, TRANSPORT_NAMES[t]] for a, b, t in CONNECTIONS],
    "police": list(POLICE_BOTS), "fugitive": list(FUGITIVE_BOTS),
    "revealRounds": list(REVEAL_ROUNDS),
}


class Refused(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _whole_number(body, name, low, high, default=None):
    value = body.get(name, default)
    if type(value) is not int or not low <= value <= high:
        raise Refused(400, f"{name} must be a whole number from {low} to {high}")
    return value


class _Games:
    """The most recent games. Each has a lock so two requests cannot both move it on."""

    def __init__(self):
        self._lock = threading.Lock()
        self._games = OrderedDict()
        self._next = 1

    def add(self, match):
        with self._lock:
            number, self._next = self._next, self._next + 1
            self._games[number] = (match, threading.Lock())
            while len(self._games) > KEPT_GAMES:
                self._games.popitem(last=False)
            return number

    def frame(self, number, index, show):
        with self._lock:
            found = self._games.get(number)
        if not found:
            raise Refused(404, "This game is no longer open. Start it again.")
        match, lock = found
        try:
            with lock:
                return match.frame(index, show)
        except IndexError:
            raise Refused(404, "That move has not been played.") from None


def _simulation_report(result):
    def side(code, wins):
        low, high = margin(wins, result.games)
        found = np.flatnonzero(result.winners == code)
        return {"wins": wins, "low": low, "high": high,
                "example": result.first_seed + int(found[0]) if len(found) else None}
    return {"games": result.games, "endings": result.endings,
            "averageCaptureRound": result.average_capture_round,
            "police": side(POLICE_WIN, result.police_wins),
            "fugitive": side(FUGITIVE_WINS, result.fugitive_wins)}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self._answer(self._get)

    def do_POST(self):
        self._answer(self._post)

    def log_message(self, *_):
        pass

    def _answer(self, work):
        try:
            # Refusing other names stops a website from reaching us through its own domain.
            if urlsplit(f"//{self.headers.get('Host', '')}").hostname not in _LOCAL_NAMES:
                raise Refused(403, "Open the viewer at 127.0.0.1.")
            code, kind, data = work()
        except Refused as problem:
            self.close_connection = True  # the request body may be unread
            code, kind = problem.code, "application/json"
            data = json.dumps({"error": str(problem)}).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _get(self):
        url = urlsplit(self.path)
        if url.path in _FILES:
            name, kind = _FILES[url.path]
            return 200, kind, (_STATIC / name).read_bytes()
        if url.path == "/api/board":
            return self._json(BOARD)
        wanted = _FRAME.fullmatch(url.path)
        if wanted:
            show = parse_qs(url.query).get("show") == ["1"]
            number, index = map(int, wanted.groups())
            return self._json(self.server.games.frame(number, index, show))
        raise Refused(404, "There is nothing at this address.")

    def _post(self):
        body = self._body()
        path = urlsplit(self.path).path
        try:
            police, fugitive = body["police"], body["fugitive"]
            seed = _whole_number(body, "seed", 0, MAX_SEED, secrets.randbelow(10**9))
            if path == "/api/games":
                return self._json({"id": self.server.games.add(Match(police, fugitive, seed)),
                                   "seed": seed})
            if path == "/api/simulate":
                games = _whole_number(body, "games", 1, MAX_SIMULATED)
                with self.server.simulating:  # one parallel job at a time
                    return self._json(_simulation_report(simulate(games, police, fugitive, seed)))
        except KeyError as missing:
            raise Refused(400, f"missing {missing}") from None
        except (TypeError, ValueError) as problem:
            raise Refused(400, str(problem)) from None
        raise Refused(404, "There is nothing at this address.")

    def _body(self):
        if self.headers.get_content_type() != "application/json":
            raise Refused(415, "Send JSON.")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= MAX_BODY:
                raise Refused(413, "That request is too large.")
            body = json.loads(self.rfile.read(length))
        except ValueError:
            raise Refused(400, "That is not valid JSON.") from None
        if not isinstance(body, dict):
            raise Refused(400, "Send a JSON object.")
        return body

    @staticmethod
    def _json(value):
        return 200, "application/json", json.dumps(value).encode()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, reuse would let two viewers share a port


def make_server(port):
    server = _Server(("127.0.0.1", port), _Handler)
    server.games = _Games()
    server.simulating = threading.Lock()
    return server
