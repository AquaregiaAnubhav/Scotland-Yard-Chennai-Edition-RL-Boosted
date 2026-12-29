"""Start the viewer: python -m viewer"""
import argparse

from sim import simulate
from viewer.browser import open_page
from viewer.server import make_server


def main():
    parser = argparse.ArgumentParser(prog="python -m viewer", description="Watch bots play.")
    parser.add_argument("--port", type=int, default=8199)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()
    print("Getting ready. This takes about half a minute after a code change.", flush=True)
    simulate(1, "net", "ghost")  # compile before the first click
    try:
        server = make_server(args.port)
    except OSError as problem:
        parser.error(f"cannot use port {args.port} ({problem}); try --port {args.port + 1}")
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Viewer running at {address}  (press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        open_page(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
