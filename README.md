# Scotland-yard-RL

An unofficial reinforcement learning project based on the rules of the board game Scotland
Yard. Five officers hunt one fugitive, Mr. X, who is only seen every few rounds. The aim is to watch bots play, run
thousands of games, and train a strong fugitive with reinforcement learning.

This is a hobby project. It is not connected to or endorsed by the game's publisher, and it
does not include the published board's artwork.

## Progress

- [x] 1. Board and rules
- [x] 2. Simple bots and fast simulation
- [x] 3. Viewer
- [x] 4. Tree search and tournament
- [x] 5. Train the fugitive
- [x] 6. Learning tools
- [x] 7. Train both sides

The full plan is in [plan.md](plan.md).

## Set up (Windows)

You need [Git](https://git-scm.com) and Python 3.12 or newer. The trained players are included.

    git clone https://github.com/AquaregiaAnubhav/Scotland-yard-RL.git
    cd Scotland-yard-RL
    python -m venv .venv
    .venv\Scripts\python -m pip install -e ".[train]"
    .venv\Scripts\python -m viewer

The install downloads about 1 GB, mostly PyTorch, which the trained players need. The first
start takes about half a minute. To run the tests, install `".[train,dev]"` and run
`.venv\Scripts\python -m pytest`.

## Watch games

    .venv\Scripts\python -m viewer

This opens http://127.0.0.1:8199 in Brave if it is installed, or your usual browser. Choose a strategy for each officer and
Mr. X, set the wait between moves, and switch Mr. X on or off. Fog covers the city except
where Mr. X could be. While Mr. X is switched off, his station is not sent to the page.
Space plays or pauses, and the arrow keys step back and forward.

"Play many games" runs the same line-up without the map and offers one win for each side
to watch. The server only accepts connections from this computer.

## Train Mr. X

    .venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/xpu
    .venv\Scripts\python -m train

The install line is for Intel graphics. Mr. X is rewarded only for winning (+1) or losing
(-1). He first plays a million games against the quick police, then two hours against real
light search police. An exam against medium and heavy search police, which he never trains
against, compares the versions from before and after those two hours.

The version in `models/mr-x.pt` escaped heavy search police in 424 of 500 exam games (85%).
The best hand-written fugitive manages about 4 in 10.

The full run takes several hours. Progress goes to `runs/log.txt`. If it is stopped, run the
same command to carry on.

### Train both sides

    .venv\Scripts\python -m train.rivals

The police learn too, rewarded as a team for winning, without ever being told where Mr. X
is. The sides then take turns: each trains against the other's newest and older versions.
This needs the files in `runs/` from `python -m train`, takes many hours,
and can be stopped and resumed. After five rounds, the trained police caught `learned` in 96%
of 20,000 games and `learned-2`, who trained against them, in 54%. With little free memory, add `--device cpu --minutes 45`.

## Use the engine

    from engine import new_game, legal_actions, play, decode

    game = new_game(seed=1)
    print(game.positions)                        # fugitive, then officers 1 to 5
    game = play(game, legal_actions(game)[0])
    print(game.log, len(game.possible))

### Play

Press "Play as Mr. X" or "Play as the police", or choose "You" for any officers in the
line-up and let bots play the rest. Your choices are ringed on the map. "Show a hint" gives
the trained player's three favourite moves, and you can take moves back. When you play
police, the server keeps Mr. X's station secret until the game ends.

### Learn from the trained Mr. X

"Why this move?" shows his chance of escaping, how it ran through the game, and his three
favourite moves with the facts behind each. Click a round on the line to go back to it. With
another strategy playing, it shows what he would have done. It stays hidden while Mr. X is.

"See his habits" sums up how he uses black tickets, double moves and stations, and "His
narrowest escapes" replays games he nearly lost. These come from `python -m train.study`,
which also corrects his estimates: he is overconfident against strong police.

## Simulate games

    .venv\Scripts\python -m sim --games 1000 --police net --fugitive ghost
    .venv\Scripts\python -m sim --games 1000 --police net,net,chaser,blocker,random
    .venv\Scripts\python -m sim --games 10000 --table
    .venv\Scripts\python -m sim --tournament

| Police | Idea |
|---|---|
| `random` | any legal move |
| `chaser` | guess one possible location and head for it |
| `net` | get close to every possible location |
| `blocker` | cover the places teammates are not covering |
| `search-light`, `-medium`, `-heavy` | play out 1,000, 5,000 or 20,000 futures before each move |
| `learned` | a trained team, in `models/police.pt` (needs PyTorch) |

| Fugitive | Idea |
|---|---|
| `random` | any legal move |
| `runner` | stay as far as possible from the nearest officer |
| `ghost` | stay out of reach, then keep the most hiding places open |
| `search-light`, `-medium`, `-heavy` | play out 1,000, 5,000 or 20,000 futures before each move |
| `learned` | trained against bots only, in `models/mr-x.pt` (needs PyTorch) |
| `learned-2` | then trained in turn with the police, in `models/mr-x-2.pt` |

`--table` compares the quick strategies. `--tournament` plays every pairing, including the
slow searches, and saves each result to `results/tournament.json`. If it is stopped, it
carries on from there. The viewer shows the results under "Compare all strategies".

Police strategies never receive the fugitive's real location. Heavy work runs only on
the processor's performance cores (`engine/cores.py`). After any code change, the first
run takes about half a minute to compile.

## Code

- `board/`: stations and connections
- `engine/core.py`: the compiled rules
- `engine/game.py`: a checked, readable wrapper
- `bots/`: strategies
- `sim/`: batch games and results
- `viewer/`: the local server and web page
- `train/`: reinforcement learning

Third-party data is credited in [THIRD_PARTY.md](THIRD_PARTY.md).
