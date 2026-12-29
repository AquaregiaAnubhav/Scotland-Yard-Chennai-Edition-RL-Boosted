# Plan: watch, simulate and train a Mr. X

# Brief

## What we are building

A program on your laptop that does three things:

1. **Watch.** Five police bots and one Mr. X play on a board in your browser, at a speed you control.
2. **Simulate.** Run 100 or 1,000 games without graphics and see how often each side wins.
3. **Train.** Mr. X plays very large numbers of games, rewarded only for winning. You then watch the result to learn how to play well yourself.

Your goal is the strongest Mr. X we can build, so you can learn from it. Every choice below serves that.

## What you decided

- Classic rules: 5 police, 24 rounds, Mr. X revealed on rounds 3, 8, 13, 18 and 24. Details are in [A1](#a1-rules).
- Mr. X is rewarded for winning and nothing else.
- Phase 1 trains only Mr. X. Phase 2 trains the police as well.
- Before a watched game, you choose each officer's strategy and Mr. X's strategy on screen. Training runs take these choices from a settings file and draw nothing.
- A switch shows or hides where Mr. X really is.
- Everything runs on this laptop.

## How the board will look

**It will play the same and feel familiar, but the artwork, name and colours will be my own, not a copy of the published board.**

- **The same:** station numbers 1 to 199, the connections between them, and roughly where each station sits. If you know where station 67 is, you will find it in the same area.
- **Mine:** the background, streets, river, station markers, pieces, colours and title.
- **Easy to read:** taxi, bus, Underground and boat lines each get a distinct colour and line style, with a legend.
- **Closest match:** if you own the board, you can add your own photo of it as the backdrop. It stays on your laptop, and the pieces move on top of it.

```
+--------------------------------------------+---------------------+
|                                            | Round 9 of 24       |
|                                            | Next reveal: 13     |
|              BOARD                         | [x] Show Mr. X      |
|   numbered stations, coloured lines,       | [x] Possible places |
|   5 police pieces, Mr. X,                  |---------------------|
|   glowing possible locations               | Mr. X's tickets     |
|                                            | T  B  ?  T  U  ...  |
|                                            |---------------------|
|                                            | Police 1..5:        |
|                                            | strategy + tickets  |
+--------------------------------------------+---------------------+
| [Back] [Pause] [Step]   Delay per move: 0 s ----o------- 10 s    |
+------------------------------------------------------------------+
| Why this move?  best 3 options, chance of winning, hiding places |
+------------------------------------------------------------------+
```

The slider sets the **minimum** time per move. If a bot needs longer to think, the game waits for it.

The "Why this move?" panel and replays are my additions. You want to learn from Mr. X, and seeing the moves it rejected teaches more than seeing only the move it made. More in [A5](#a5-viewer).

## What already exists

- **Ready-trained bots:** I found none to download. My search was broad but not exhaustive. We will build our own.
- **The strongest published bot I found** is DeepMind's Student of Games. It won 55% of its games against the best earlier bot, playing both roles. I found no released weights.
- **Useful code:** one MIT-licensed Java project contains tree-search ideas and board connections we can reuse.

Sources and what I could not confirm are in [A8](#a8-sources).

## The bots you can mix and match

**Police**

1. **Random.** The baseline.
2. **Chaser.** Heads for one assumed Mr. X location.
3. **Net.** Gets closer to all the places Mr. X could be.
4. **Blocker.** Covers exits and transport hubs and avoids bunching up.
5. **Tree search.** Plays out many possible futures before moving. It comes in light, medium and heavy strengths.
6. **Learned.** Arrives in Phase 2.

**Mr. X**

1. **Random.**
2. **Runner.** Stays as far as possible from the nearest officer.
3. **Ghost.** Keeps the largest number of possible hiding places.
4. **Tree search.**
5. **Learned.** The goal of the project.

You can give one strategy to the whole police team or a different one to each officer. Officers always share what they know, as in the real game. Details are in [A3](#a3-bots).

## Is tree-search police really the toughest?

Probably, but we should test it. In the main research paper, tree-search police clearly beat the other search method tried. A separate thesis found that a simple chasing strategy beat tree search, though on small artificial maps and not on this board.

So before training, all the bots play a tournament. The winner becomes the opponent Mr. X has to beat.

**A correction to what I told you earlier:** I said strong police win about 64% of the time. With better teamwork settings, the same paper reports 76% to 83%. A strong Mr. X is therefore a harder target than I suggested.

## The main problem, and the way around it

Heavy tree search is too slow to train against directly. A full game has up to 120 police moves. If each takes one second, a million games would take about **87 days** using all 16 cores. At a hundredth of a second per move, it would take about **21 hours**. These are calculations, not measurements. The working is in [A6](#a6-speed).

So Mr. X climbs a ladder:

1. Learn the basics against the fast bots (Random, Chaser, Net, Blocker).
2. Move up to light tree search. In the paper, even a light version won about 56% of games against a tree-search Mr. X.
3. Train a small, fast neural network to imitate heavy tree search, then play huge numbers of games against that imitation.
4. Test against the real heavy version. It is used for testing, not for bulk training.

Mr. X always faces a mixture of opponents, so it learns the game rather than one opponent's habits.

## How Mr. X learns

I considered three methods:

- **PPO, my pick to start.** It learns by playing and gradually favours moves that led to wins. It is dependable, copes with illegal moves cleanly, and suits fast simulation.
- **DQN.** Simpler, and used by a student project I found, but I expect it to cope less well as opponents change.
- **Network plus search, in the style of AlphaZero.** Probably the strongest, but slower and harder to get right.

**Recommendation:** start with PPO, then add search on top of the trained network when it plays. That gives us a working Mr. X sooner and still leads towards the strongest version.

The reward is +1 for a win and -1 for a loss. There are no bonus points for surviving longer or keeping tickets.

You said you do not care about statistics, so win rate will never be part of the reward. I will still measure it, because it is the only way to tell which saved version is strongest. The full design is in [A4](#a4-training).

## Phase 2: both sides learn

The police become one learned team that moves all five officers. The two sides take turns improving, each playing against a collection of the other's older versions. Without that collection, they tend to go in circles and forget how to beat earlier strategies.

This should move towards the balance you described, but it is not guaranteed to reach a perfect one. We will know it is working if each new version also beats the older ones.

## Build order

Each step ends with something you can see or run.

1. **Board and rules.** The network, tickets, reveals, double moves and win conditions, all tested. *You get a correct game engine.*
2. **Simple bots and fast simulation.** *You can run 1,000 games and see who wins.*
3. **Viewer.** Strategy menus, delay slider, Mr. X switch, replay. *You can sit back and watch.*
4. **Tree search and tournament.** *You learn which police team is toughest.*
5. **Train Mr. X.** Climb the ladder and save versions along the way. *You watch Mr. X go from hopeless to good.*
6. **Learn from it.** The "Why this move?" panel, saved great escapes, and a summary of its habits. *You get lessons for your own play.*
7. **Phase 2.** Train the police, then alternate. *You watch two learned sides compete.*

You can stop, change direction or replay old versions after any step. The checks for each step are in [A7](#a7-checks).

## Technology

- **Python** for the game, bots and training.
- **Numba** to make the engine fast. It needs no separate compiler, and your laptop has none installed. If it is too slow, we switch the engine to Rust.
- **PyTorch** for learning. Its documentation lists your laptop's type of Intel Arc graphics as supported on Windows, so we can test whether that beats the processor.
- **A local web page** for the viewer. Nothing is uploaded.

The alternatives are in [A2](#a2-engine).

## Main risks

- **Training is too slow.** We measure speed in step 2, before relying on millions of games.
- **Mr. X only learns to exploit one bot.** Mixed opponents, plus a test opponent it never trains against.
- **A rules bug teaches the wrong lesson.** The rules are tested before any training, and you can watch games to spot anything odd.
- **Win-only reward learns slowly at first.** We start with easier opponents instead of adding bonus rewards.
- **Laptop heat and battery.** Training saves regularly, can be paused and resumed, and leaves some cores free.

## What I need from you

1. **Check three taxi links on your board, if you have one.** The three datasets I compared disagree only on these: **13-14**, **99-112** and **159-198**. Without an answer, I will include the last two and leave out 13-14, because that is what two of the three say.
2. **Tell me if you want your own board photo as the backdrop.** This is optional and can be added later.
3. **Comment on anything you want changed, then tell me to start.** I will begin with step 1 only.

---

# Appendix

## A1 Rules

**Setup**
- 199 stations. Six players start on different stations drawn at random from 18 starting stations.
- Starting stations in the MIT-licensed project: 13, 26, 34, 50, 53, 62, 91, 94, 103, 112, 117, 132, 138, 141, 155, 174, 197, 198.
- Each officer has 10 taxi, 8 bus and 4 Underground tickets.
- Mr. X has 4 taxi, 3 bus, 3 Underground, 5 black and 2 double-move tickets.

**Play**
- Mr. X moves first each round, then officers 1 to 5 in order.
- A move follows one connection and spends the matching ticket. No two players may share a station, except when an officer captures Mr. X.
- Tickets spent by officers go to Mr. X. Tickets spent by Mr. X leave the game.
- A black ticket works on any connection, including boats, and hides which transport was used.
- A double move is two moves in a row. Each counts as its own round, and the police do not move in between. If the first lands on a reveal round, Mr. X is shown at that point.
- The police always see which ticket Mr. X used.

**Ending**
- Police win when an officer moves onto Mr. X's station.
- Mr. X wins by surviving 24 rounds, or when no officer can move.
- An officer with no legal move passes.

**To confirm against your rulebook**
- If Mr. X has no legal move, I will count it as a police win. The paper does not cover this case.

**Board data**
- Connections compared across three public projects:
  - Dataset 1: 346 taxi, 99 bus, 20 Underground, 3 boat.
  - Dataset 2: identical, but without taxi link 13-14.
  - Dataset 3 (MIT): also without 13-14, 99-112 and 159-198.
- All 199 stations are connected to each other. The most neighbours any station has is 13.
- I will build from the MIT-licensed connections and correct the disputed links. The other two projects state no licence, so I will use them only for checking.
- I will set station positions myself, guided by your photo if you provide one.

## A2 Engine

**Options**
- **Python with Numba (pick).** One language, no compiler to install, runs across cores. Weakness: tree search must be written with plain arrays, which is less readable.
- **Rust with a Python wrapper.** Probably the fastest and very safe across cores. Weakness: a new toolchain and a second language.
- **Plain Python.** Easiest to read, but I expect it to be far too slow for millions of games.

**Design**
- A game state is a small set of fixed-size arrays, so copying it for tree search is cheap.
- The engine alone decides which moves are legal. The viewer, simulator and trainer all use it, so they cannot disagree about the rules.
- Shortest distances between all station pairs are calculated once and stored.
- The set of places Mr. X could be is updated after every ticket, reveal and police move.
- Each game has a seed, so any game can be replayed exactly.
- Bots receive only what their role may know. Police bots never receive Mr. X's true location.

**Environment**
- A separate Python environment for this project. You have Python 3.12.10 and NumPy 2.5.4. I have not confirmed that Numba supports that NumPy version, so the project will pin a compatible one.

**Layout**

    board/     stations, connections, drawing positions
    engine/    rules, legal moves, possible locations
    bots/      one file per strategy
    sim/       batch games and tournaments
    train/     learning, saved versions, settings files
    viewer/    local server and web page
    tests/

## A3 Bots

**What police bots know:** all officer positions and tickets, Mr. X's ticket history, past reveals, and the resulting set of possible locations.

**Police**
- **Random:** any legal move.
- **Chaser:** picks one possible location as the target and takes the shortest route. Known in the paper as "Chase Assumed Location".
- **Net:** minimises the total distance to all possible locations. Known in the paper as "Minimize Total Distance".
- **Blocker:** my own design. It rewards shrinking the possible set, covering Underground stations and spreading out.
- **Tree search:** Monte Carlo tree search with these additions from the paper:
  - Playouts that mix simple strategy with some random moves.
  - A different guess at Mr. X's location in each simulation, all sharing one tree.
  - Location weighting, so more likely hiding places are guessed more often.
  - Teamwork reward: the officer who makes the capture scores slightly more than the others, so no officer gets lazy or selfish.

**Mr. X**
- **Random.**
- **Runner:** maximises distance to the closest officer. Known in the paper as "Maximize Closest Distance".
- **Ghost:** my own design. It maximises possible locations after the move, subject to not being capturable next turn.
- **Tree search:** uses rules for spending special tickets. In the paper, these raised Mr. X's win rate from 19.4% to 34.0%:
  - No black tickets in rounds 1 and 2, on reveal rounds, or when only taxis were possible, unless at a boat station.
  - Double moves only when capture is otherwise possible next turn.

These ticket rules apply only to the tree-search bot. The learned Mr. X is free to discover its own.

**Mixed teams:** each officer moves using their own strategy. A tree-search officer plans as if its teammates will also look for the best team move.

**Published results for reference**
- Tree-search police against tree-search Mr. X, both at 1 second per move: police won 81.2%.
- Police win rate by simulations per move, using the best teamwork setting for each:
  - 1,000: 55.6%
  - 2,500: 64.5%
  - 10,000: 76.2%
  - 100,000: 83.4%
- Our numbers will differ, because our implementation will.

## A4 Training

**Why Phase 1 is easier than it looks:** Mr. X knows everything except how the police will choose. Against fixed police, this is an ordinary learning problem with no hidden board information, so a standard method and a network without memory are enough. That stops being true in Phase 2, when both sides adapt.

**What the network sees**
- Mr. X's position, five officer positions, and all possible locations from the police's point of view.
- All tickets, the round, the rounds until the next reveal, and the last revealed station.
- Whether Mr. X is in the middle of a double move.

**What it chooses**
- A destination, a ticket (taxi, bus, Underground or black), and whether to start a double move.
- That is 199 x 4 x 2 = 1,592 combinations. Illegal ones are blocked before it chooses.

**Network:** start with a few layers of 512 units. DeepMind used six layers of 512 for this game, so a small network is reasonable. Try a version that understands the station network directly if progress stalls.

**Outputs:** a probability for each move and an estimated chance of winning. The viewer's "Why this move?" panel uses both.

**Software:** MaskablePPO from sb3-contrib supports blocking illegal moves. I will use it to get a trusted first result. If passing data to it becomes the bottleneck, I will write a compact PPO that works on large batches.

**The ladder**
- Move up when Mr. X wins most of its games at the current level. The threshold is a setting.
- Keep some games against earlier levels, so it does not forget.
- Hold back one police line-up that is never used in training.

**Imitation police:** record many positions with heavy tree search's chosen move, train a small network to copy them, and check its strength against the original before using it.

**Choosing the strongest version**
- Every saved version plays the same fixed set of police teams, from the same starting positions.
- Rank by results against the toughest teams, with the held-out team as a check on overfitting.

**Adding search:** the trained network suggests promising moves and judges positions, while tree search looks ahead. Keep it only if it beats the network alone.

**Phase 2**
- One police network chooses for all five officers in turn, using shared information.
- Alternate: train the police against a pool of Mr. X versions, then Mr. X against a pool of police versions.
- Keep the simple and tree-search bots in both pools.
- Expect strong Mr. X play to be partly random. A predictable Mr. X is easy to catch.

## A5 Viewer

**Before the game**
- A menu for each officer, a "same for all" shortcut, and a menu for Mr. X.
- Think-time setting for tree-search bots.
- Optional seed for repeating a game.

**During the game**
- Delay slider from 0 to 10 seconds, pause, single step and step back.
- "Show Mr. X" switch. When off, you see only what the police know.
- "Possible places" switch, which makes every possible Mr. X location glow.
- Ticket history, ticket counts and a round track with reveal rounds marked.
- Mr. X's trail, shown only when he is visible.

**After the game**
- Replay with Mr. X visible, or guess along with him hidden.
- Save a game to a favourites list.

**Quick simulation page**
- Choose the line-up and 100 or 1,000 games, with a progress bar and a cancel button.
- Shows wins per side, average capture round, and how the games ended.
- Shows the margin of error: about 10 points either way for 100 games, and about 3 for 1,000.

**Learning tools (step 6)**
- When it spends black tickets and double moves, which stations it prefers, and what it does just before and after a reveal.
- Possible later extra: play against the bots yourself.

**Build:** a small local Python server and one page drawn with SVG, so it stays sharp when you zoom.

## A6 Speed

**Your laptop:** Intel Core Ultra 7 155H, 16 cores, 22 threads, 23.5 GB RAM, Intel Arc graphics, no NVIDIA card, about 239 GB free on D:.

**Tree-search arithmetic**
- 24 rounds x 5 officers = up to 120 police moves per game. Double moves and early captures reduce this.
- 1 second per move: 120 seconds per game. Sixteen at once gives about 11,500 games a day, or about 87 days for a million.
- 0.01 seconds per move: about 21 hours for a million.
- A 1,000-game simulation at 0.1 seconds per move takes about 12.5 minutes.
- This assumes perfect use of 16 cores. Some of this chip's cores are slower than others, so expect worse.

**Speed gate (step 2)**
- Target: at least 1,000 complete games a second with simple bots, which is a million in about 17 minutes.
- If we miss it, profile first, then decide on Rust.
- Training will be slower than this, because the network also has to run and learn. We measure that at the start of step 5.

## A7 Checks

- **Step 1:** every rule in A1 has a test. Thousands of random games run without an illegal state. The board matches the agreed connection list.
- **Step 2:** the same seed gives the same game. The speed gate is measured. Mr. X's true location is always within the police's possible set.
- **Step 3:** I run the viewer in a real browser and check each control. With the switch off, Mr. X's location is not sent to the page at all.
- **Step 4:** more thinking time makes tree search stronger. The tournament is published in the app.
- **Step 5:** Mr. X first learns to beat Random police. If it cannot, something is broken, and we fix that before going further.
- **Step 6:** the panel's estimated chance of winning is compared with real outcomes.
- **Step 7:** new versions are tested against old ones, not only the latest opponent.

**Project housekeeping when we start:** copy this plan into the project as `plan.md`, set up git, and save decisions to project memory, as your CLAUDE.md asks.

## A8 Sources

**Read directly**
- [Nijssen and Winands, tree search for this game](https://dke.maastrichtuniversity.nl/pim.nijssen/pub/tciaig.pdf): rules, strategies and win rates.
- [Student of Games, DeepMind](https://arxiv.org/abs/2112.03178): the 55% result and the network size.
- [Leiden thesis on Cops and Robbers](https://theses.liacs.nl/pdf/2018-2019-VarkevisserFE.pdf): simple chasing beat tree search on small artificial maps.
- [Java tree-search project, MIT](https://github.com/inejc/scotland-yard): strategies, connections and starting stations.
- [Station and connection dataset, no stated licence](https://github.com/AlexElvers/scotland-yard-data).
- [University coursework with board data, no stated licence](https://github.com/jacob-pro/scotland-yard).
- [PyTorch notes on Intel graphics](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/get_start_xpu.md).
- [MaskablePPO documentation](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html).

**Read in summary**
- [2024 blog on RL for this game](https://jenashauryasikt.github.io/blog/scotland-yard): reports about 9-10% wins for a random Mr. X, about 50% for DQN against randomly moving police, and over 60% for tree search. It gives few details, so treat these as rough.

**Not confirmed**
- Whether trained weights exist somewhere I did not look. One small [RL repository](https://github.com/PNR-1/ScotlandYardRL) has code and logs. I listed only part of its files and saw no trained model.
- Real speed on your laptop. Nothing has been benchmarked yet.
