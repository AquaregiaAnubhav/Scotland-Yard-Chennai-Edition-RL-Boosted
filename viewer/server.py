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

from board import CONNECTIONS, MAP_HEIGHT, MAP_POSITIONS, MAP_WIDTH, TRANSPORT_NAMES
from bots import bot_number
from engine import FUGITIVE_WINS, POLICE_WIN, REVEAL_ROUNDS
from engine.jit import ROOT
from sim import Cancelled, line_up, margin, simulate, tournament
from viewer.match import FUGITIVE_BOTS, POLICE_BOTS, Match, NotYourMove

_STATIC = Path(__file__).with_name("static")
_FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
_FRAME = re.compile(r"/api/games/(\d+)/frames/(\d+)")
_HINT = re.compile(r"/api/games/(\d+)/hints/(\d+)")
_MOVES = re.compile(r"/api/games/(\d+)/moves")
_JOB = re.compile(r"/api/jobs/(\d+)")
_CANCEL = re.compile(r"/api/jobs/(\d+)/cancel")
# Written by python -m train.study
LESSONS = {name: ROOT / "results" / f"{name}.json" for name in ("habits", "escapes")}
_LOCAL_NAMES = {"127.0.0.1", "localhost"}
MAX_SIMULATED = 1_000_000
MAX_SEED = 2**31 - 1
MAX_BODY = 10_000
KEPT_GAMES = 50
KEPT_JOBS = 50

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

    def use(self, number, work):
        """Run `work` on one game, with nobody else using it."""
        with self._lock:
            found = self._games.get(number)
        if not found:
            raise Refused(404, "This game is no longer open. Start it again.")
        match, lock = found
        try:
            with lock:
                return work(match)
        except IndexError:
            raise Refused(404, "That move has not been played.") from None
        except NotYourMove as problem:
            raise Refused(409, str(problem)) from None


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


class _Jobs:
    """Simulations, run one at a time in the background. Each uses every fast core."""

    def __init__(self):
        self._lock = threading.Lock()
        self._turn = threading.Lock()
        self._jobs = OrderedDict()
        self._next = 1

    def start(self, games, police, fugitive, seed):
        line_up(police)  # refuse mistakes now rather than in the background
        bot_number(fugitive, "fugitive")
        job = {"running": True, "cancelled": False, "done": 0, "games": games, "report": None,
               "error": None}
        with self._lock:
            number, self._next = self._next, self._next + 1
            self._jobs[number] = job
            for old in [n for n, j in self._jobs.items() if not j["running"]][:-KEPT_JOBS]:
                del self._jobs[old]
        threading.Thread(target=self._run, args=(job, games, police, fugitive, seed),
                         daemon=True).start()
        return number

    def _run(self, job, *line):
        def progress(done):
            job["done"] = done
            return not job["cancelled"]
        try:
            with self._turn:
                if not job["cancelled"]:
                    result = simulate(*line, on_progress=progress)
                    job["report"] = _simulation_report(result)
        except Cancelled:
            pass
        except Exception as problem:  # show it on the page instead of waiting for ever
            job["error"] = f"The simulation failed: {problem}"
        finally:
            job["running"] = False

    def state(self, number):
        with self._lock:
            if number not in self._jobs:
                raise Refused(404, "This simulation is no longer available.")
            return self._jobs[number]

    def cancel(self, number):
        job = self.state(number)
        if job["running"]:
            job["cancelled"] = True
        return job


def tournament_summary():
    results = tournament.load(tournament.RESULTS)
    missing = sum(f not in results.get(p, {}) for p in POLICE_BOTS for f in FUGITIVE_BOTS)
    return {"results": results, "missing": missing,
            "toughest": None if missing else list(tournament.toughest(results))}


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
        if url.path == "/api/tournament":
            return self._json(tournament_summary())
        if url.path == "/api/lessons":
            return self._json({name: json.loads(path.read_text(encoding="utf-8")) if path.exists()
                               else None for name, path in LESSONS.items()})
        job = _JOB.fullmatch(url.path)
        if job:
            return self._json(self.server.jobs.state(int(job[1])))
        wanted = _FRAME.fullmatch(url.path)
        if wanted:
            show = parse_qs(url.query).get("show") == ["1"]
            number, index = map(int, wanted.groups())
            return self._json(self.server.games.use(number, lambda m: m.frame(index, show)))
        hint = _HINT.fullmatch(url.path)
        if hint:
            number, index = map(int, hint.groups())
            return self._json(self.server.games.use(number, lambda m: m.hint(index)))
        raise Refused(404, "There is nothing at this address.")

    def _post(self):
        body = self._body()
        path = urlsplit(self.path).path
        cancelled = _CANCEL.fullmatch(path)
        if cancelled:
            return self._json(self.server.jobs.cancel(int(cancelled[1])))
        moves = _MOVES.fullmatch(path)
        try:
            if moves:
                index = _whole_number(body, "index", 0, 1000)
                action = _whole_number(body, "action", 0, 2000)
                self.server.games.use(int(moves[1]), lambda m: m.move(index, action))
                return self._json({"index": index + 1})
            police, fugitive = body["police"], body["fugitive"]
            seed = _whole_number(body, "seed", 0, MAX_SEED, secrets.randbelow(10**9))
            if path == "/api/games":
                return self._json({"id": self.server.games.add(Match(police, fugitive, seed)),
                                   "seed": seed})
            if path == "/api/simulate":
                games = _whole_number(body, "games", 1, MAX_SIMULATED)
                return self._json({"job": self.server.jobs.start(games, police, fugitive, seed)})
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
    server.jobs = _Jobs()
    return server
