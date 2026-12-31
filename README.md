# Scotland Yard (Chennai - Edition) | RL Boosted

Hunt a hidden fugitive across a painted Chennai with 199 stations, or be the fugitive. Play against bots that
taught themselves the game, or sit back and watch them play each other.

![The trained police hunting Mr. X across Chennai](docs/watch.png)

- **Play** as Mr. X, as the whole police team, or as just some of the officers.
- **Watch** eight kinds of police and eight kinds of Mr. X, at any speed.
- **Learn** from the trained players: hints, reasons for each move, and take-backs.
- **Experiment** by running thousands of games, or training your own players.

Everything runs on your own computer. The trained players are included, so you do not have to
train anything.

> **Unofficial fan project.** It follows the rules of the board game Scotland Yard but is not
> connected to or endorsed by its publisher. The Chennai map, pieces and page design
> were made for this project, and none of the published board's artwork is included.

**Contents:** [Install](#install) | [Start and stop](#start-and-stop) |
[How the game works](#how-the-game-works) | [Play](#play) | [Watch](#watch) |
[Learn](#learn-from-the-trained-mr-x) | [The bots](#the-bots) |
[Many games](#run-many-games) | [Train](#train-your-own-players) |
[Problems](#if-something-goes-wrong) | [Code](#for-programmers)

## Install

You do this once. It takes a few minutes and about 1 GB of disk space.

### 1. Get Git and Python

| | Where | Note |
|---|---|---|
| Git | [git-scm.com](https://git-scm.com) | The standard options are fine |
| Python 3.12 or newer, 64-bit | [python.org](https://www.python.org/downloads/) | On Windows, tick **Add python.exe to PATH** in the installer |

To check them, open a **new** terminal (on Windows, search for *PowerShell* in the Start menu)
and type these. Each should print a version number:

    git --version
    python --version

### 2. Download and install the game

**Windows** (tested on Windows 11). Paste these lines one at a time:

    git clone https://github.com/AquaregiaAnubhav/Scotland-Yard-Chennai-Edition-RL-Boosted.git
    cd Scotland-Yard-Chennai-Edition-RL-Boosted
    python -m venv .venv
    .venv\Scripts\python -m pip install -e ".[train]"

**Mac or Linux** (should work, but has not been tested):

    git clone https://github.com/AquaregiaAnubhav/Scotland-Yard-Chennai-Edition-RL-Boosted.git
    cd Scotland-Yard-Chennai-Edition-RL-Boosted
    python3 -m venv .venv
    .venv/bin/python -m pip install -e ".[train]"

What these do: download the project, enter its folder, make a private space for its Python
packages (`.venv`), and install them there. The last step is the slow one. It may look stuck,
but it is downloading PyTorch, which the trained players need.

The rest of this page uses the Windows form. On Mac or Linux, write `.venv/bin/python`
wherever you see `.venv\Scripts\python`.

## Start and stop

From the project folder:

    .venv\Scripts\python -m viewer

The game opens in your browser (Brave if you have it, otherwise your usual one). If it does
not, go to http://127.0.0.1:8199 yourself. The very first start takes about half a minute.

**Keep the terminal window open while you play.** To stop, press **Ctrl+C** in it or close it.

Next time, open a terminal, go to the folder with `cd`, and run the same command. You do not
need the internet, and only your own computer can reach the page.

<details>
<summary>Make a desktop shortcut (Windows)</summary>

In PowerShell, from the project folder:

    $s = (New-Object -ComObject WScript.Shell).CreateShortcut("$([Environment]::GetFolderPath('Desktop'))\Scotland Yard (RL Boosted).lnk")
    $s.TargetPath = "$PWD\.venv\Scripts\python.exe"
    $s.Arguments = "-m viewer"
    $s.WorkingDirectory = "$PWD"
    $s.Save()

</details>

## How the game works

Five officers share what they know and hunt Mr. X, who moves in secret.

- **Winning.** The police win by moving onto Mr. X's station or leaving him nowhere to go.
  Mr. X wins by lasting 24 rounds, or if no officer can move any more.
- **Turns.** Mr. X moves first each round, then officers 1 to 5. Each move follows one line to
  the next station and uses up a matching ticket. No two players can share a station.
- **What the police see.** They see which ticket Mr. X used, but not where he went. He must
  show himself after his move in rounds **3, 8, 13, 18 and 24**.

| Ticket | Mr. X starts with | Each officer starts with |
|---|---|---|
| Taxi | 4 | 10 |
| Bus | 3 | 8 |
| Metro | 3 | 4 |
| Black: any transport, even boats, without saying which | 5 | none |
| Double move: two moves in a row, using two rounds | 2 | none |

Every ticket an officer spends goes to Mr. X, so he rarely runs short. The police can.

### Reading the map

| On the map | Meaning |
|---|---|
| Yellow line in a street | Taxi |
| Blue line | Bus. It runs beside the street when a taxi joins the same two stations, and curves otherwise |
| Thick red curve | Metro |
| White dots on the river | Boat, for black tickets only |
| Red station number | The metro stops here |
| Blue bar under the number | Buses stop here |

The plain **Classic** map (see [Watch](#watch)) shows bus lines dashed in teal and metro in plum, with
a bar of each colour under the number.

![The same game on the Classic map](docs/classic.png)

A line that passes a station without its colour does not stop there. Point at a station to
light up only its own lines. Landmarks are placed to suit the game, not real geography.

## Play

![Your move as Mr. X, with a hint](docs/play.png)

In the panel on the right, under **Line-up**, press **Play as Mr. X** or **Play as the
police**. To share the police with bots, set some officers to **You**, leave the others as
bots, and press **Start new game**.

1. Your choices are ringed in blue. Click one on the map or in the list.
2. If there is more than one way to get there, choose a ticket.
3. The bots reply, and it is your turn again.

- **Show a hint** gives the trained player's three favourite moves. The percentage is how
  strongly it prefers each one.
- After each move you see what the trained player would have done.
- **Take back my last move** lets you try something else.
- When you play police, Mr. X stays hidden until the game ends. The page is never sent his
  position, so there is nothing to peek at.

**New to the game?** The trained bots are hard to beat. Start as Mr. X against **Chaser**
police, or hunt **Runner**, then work up.

## Watch

Choose a strategy for each officer and for Mr. X, then press **Start new game**.

| On the page | What it does |
|---|---|
| Wait between moves | Sets the speed, from 0 to 10 seconds |
| Pause, Step, Back | Or use the space bar and the arrow keys |
| Show Mr. X | Untick it to see only what the police know |
| Map | Switches between the painted **Chennai** map and the plain **Classic** one, even mid-game. The page remembers your choice |
| Fog | Darkens everywhere Mr. X cannot be. The glowing stations are where he might be |
| Row along the top | The ticket Mr. X used each round, and where he was seen |
| Coloured numbers beside each player | Tickets left: taxi, bus, metro, then Mr. X's black and double |
| Pointing at a station | Lists where you can go from there |
| Save this game | Keeps it in this browser, to replay later |

Good first game: leave everything as it is, untick **Show Mr. X**, and try to work out where he
is before the police do.

## Learn from the trained Mr. X

- **Why this move?** shows his chance of escaping and his three favourite moves, with facts you
  can check on the map. The line shows how his chances changed. Click a round to go back to it.
- **See his habits** sums up when he uses black tickets and double moves, and where he goes.
- **His narrowest escapes** replays five games he nearly lost.

His chances are estimates, adjusted using thousands of real results. Treat them as a guide.

## The bots

| Police | In commands | Idea |
|---|---|---|
| Random | `random` | Any legal move |
| Chaser | `chaser` | Guess one place he could be and head for it |
| Net | `net` | Get close to every place he could be |
| Blocker | `blocker` | Cover the places teammates are not covering |
| Search: light, medium, heavy | `search-light`, `search-medium`, `search-heavy` | Play out 1,000, 5,000 or 20,000 possible futures before each move |
| **Trained** | `learned` | Taught itself, by playing Mr. X |

| Mr. X | In commands | Idea |
|---|---|---|
| Random | `random` | Any legal move |
| Runner | `runner` | Stay as far as possible from the nearest officer |
| Ghost | `ghost` | Stay out of reach, then keep the most hiding places open |
| Search: light, medium, heavy | `search-light`, `search-medium`, `search-heavy` | As above |
| Trained | `learned` | Taught himself against the hand-written bots |
| **Trained, newest** | `learned-2` | Then trained in turn with the trained police |

No police bot is ever told where Mr. X really is.

**How good are they?** How often the police win:

| Police | Ghost | Search, heavy | Trained | Trained, newest |
|---|---|---|---|---|
| Blocker | 77% | 15% | 1% | 3% |
| Search, heavy | 100% | 62% | 17% | 14% |
| **Trained** | 99% | 88% | 96% | **54%** |

Match-ups with a Search player used 100 games, so those figures could be off by about 10
points. The others used 20,000. **Compare all strategies** on the page shows every pairing.

## Run many games

On the page, use **Play many games**. From a terminal:

    .venv\Scripts\python -m sim --games 1000 --police learned --fugitive learned-2
    .venv\Scripts\python -m sim --games 1000 --police net,net,chaser,blocker,random --fugitive ghost
    .venv\Scripts\python -m sim --games 10000 --table

Give one police strategy for the whole team, or five separated by commas. `--table` compares
the quick bots. `--seed` repeats exactly the same games. The quick bots play thousands of games
a second. Search bots are far slower: heavy Search police can need 20 minutes or more for
1,000 games.

`--tournament` plays every pairing and saves the results for the page. It takes a long time and
carries on where it left off if you stop it.

## Train your own players

**You do not need this to play.** Training takes many hours and works the computer hard, so
keep a laptop plugged in. The players learn by reinforcement learning (PPO). The only reward is
+1 for winning and -1 for losing: nobody tells them how to play.

    .venv\Scripts\python -m train
    .venv\Scripts\python -m train.rivals

1. The first command trains a Mr. X: a million games against the quick bots, two hours against
   Search police, then an exam.
2. The second needs the first to have finished. It trains the police and Mr. X in turn, each
   against the other's newest and older versions. It runs for about 10 hours. Use `--minutes`
   to change how long each stage lasts.

Both save every few minutes. Run the same command to carry on after stopping. Progress is
written to `runs/log.txt`, and the players are saved in `runs/`.

To use your own players in the game, load one from `runs/` and save its network into `models/`
(`mr-x.pt`, `mr-x-2.pt` or `police.pt`), for example:

    .venv\Scripts\python -c "import torch; s = torch.load('runs/police-5.pt', map_location='cpu', weights_only=False); torch.save({'policy': s['policy']}, 'models/police.pt')"

Then run `.venv\Scripts\python -m train.study` (about 25 minutes) to refresh the chances and
habits shown on the page.

**Graphics chips.** Training can use an Intel graphics chip, which was about three times faster
on the laptop this was made on but needs about 5 GB of free memory. Install that version of
PyTorch first:

    .venv\Scripts\python -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/xpu

If memory is short, use `python -m train.rivals --device cpu`. NVIDIA cards have not been tried.

## If something goes wrong

| Problem | Try this |
|---|---|
| `git` or `python` is not recognised | Install it, then open a **new** terminal. For Python, run the installer again and tick **Add python.exe to PATH** |
| `python` opens the Microsoft Store | Python is not installed yet. Get it from python.org |
| `No module named numba` or `torch` | The install step did not finish. Run the `pip install` line again |
| `No module named viewer` | You are in the wrong folder. Use `cd` to go to `Scotland-Yard-Chennai-Edition-RL-Boosted` |
| `cannot use port 8199` | It is probably already running: open http://127.0.0.1:8199. Or add `--port 8200` |
| The page says the viewer has stopped | The terminal was closed. Start it again and reload the page |
| Trained bots or hints do not work | PyTorch is missing. Run the `pip install` line again |
| It is slow to start | Normal the first time and after an update: the rules are being compiled |
| Still stuck | [Open an issue](https://github.com/AquaregiaAnubhav/Scotland-Yard-Chennai-Edition-RL-Boosted/issues) with the full error message |

**Update to the latest version:** run `git pull` in the project folder, then the `pip install`
line again.

**Remove it:** delete the project folder. Nothing is installed anywhere else, apart from any
shortcut you made.

## For programmers

| Folder | What is in it |
|---|---|
| `board/` | Stations, connections and how each line is drawn |
| `art/` | The script that works out the lines on the map |
| `engine/` | The rules. `core.py` is compiled with Numba, and `game.py` is a checked, readable wrapper |
| `bots/` | The hand-written strategies and tree search |
| `sim/` | Batch games and the tournament |
| `train/` | Reinforcement learning, and the explanations shown on the page |
| `viewer/` | The local web server and the page |
| `models/`, `results/` | The trained players and the saved results |
| `tests/` | The test suite |

Using the rules from Python:

    from engine import new_game, legal_actions, play

    game = new_game(seed=1)
    print(game.positions)                        # Mr. X, then officers 1 to 5
    game = play(game, legal_actions(game)[0])
    print(game.log, len(game.possible))          # tickets shown, places he could be

Running the tests:

    .venv\Scripts\python -m pip install -e ".[train,dev]"
    .venv\Scripts\python -m pytest

On chips that mix fast and slow cores, Windows runs use only the fast ones
(`engine/cores.py`). [plan.md](plan.md) is the original plan, and some of it changed along the
way.

## Licence and credits

The code, trained players and Chennai map are under the [MIT licence](LICENSE): you may use,
change and share them, as long as you keep the copyright notice. The licence does not cover the
name "Scotland Yard", which belongs to its owner.

The Chennai map was painted with Google Gemini for this project, over a street plan generated from
the game's own data. Station connections come from another MIT-licensed project, whose notice must be kept too.
Details and other sources are in [THIRD_PARTY.md](THIRD_PARTY.md).
