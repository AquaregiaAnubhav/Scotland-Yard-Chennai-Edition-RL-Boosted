# Night Fare

A hidden-movement pursuit game across a 199-station city: five officers hunt one
fugitive who is only seen every few rounds. The aim is to watch bots play, run
thousands of games, and train a strong fugitive with reinforcement learning.

The name, artwork and code are original. This is a hobby project and is not
connected to or endorsed by the publisher of any board game.

## Progress

- [x] 1. Board and rules
- [ ] 2. Simple bots and fast simulation
- [ ] 3. Viewer
- [ ] 4. Tree search and tournament
- [ ] 5. Train the fugitive
- [ ] 6. Learning tools
- [ ] 7. Train both sides

The full plan is in [plan.md](plan.md).

## Set up (Windows)

    python -m venv .venv
    .venv\Scripts\python -m pip install -e .[dev]
    .venv\Scripts\python -m pytest

The first run is slower because the rules are compiled once and cached.

## Use the engine

    from engine import new_game, legal_actions, play, decode

    game = new_game(seed=1)
    print(game.positions)                        # fugitive, then officers 1 to 5
    game = play(game, legal_actions(game)[0])
    print(game.log, len(game.possible))

- `board/`: stations and connections
- `engine/core.py`: the compiled rules
- `engine/game.py`: a checked, readable wrapper

Third-party data is credited in [THIRD_PARTY.md](THIRD_PARTY.md).
