![Banner](images/banner.png)
# HEXLOOPER
### A Reinforcement Learning Project
<p align="center">
<img src="images/poster.png" alt="Alt Text" width="400" height="400">
</p>

Welcome to Hexlooper!

This is a game created for AI agents to learn how to play.

Rules of the game:

 - The game environment is hexagonal grid, with an arbitrary number of players
 - Each player's starting hex is their "nest"
 - Each turn, players can move to a neigbouring hex
 - As they move, they create a "track" consisting of hexes they have travelled through
 - At each move, their "track score" increases by the length of their track (1+2+3+...)
 - Players cannot move to a hex that is included in their track (no backtracking)
 - If they somehow loop back to their nests, their track score is added to their actual score, their track and track score are cleared
 - If a player steps on the track of another player, other player's track and track score is cleared and their current hex becomes their new nest
 - Player with the highest score wins!

## Current implemented features:
 - Playable game with a custom board and player number
 - Learning with Genetic Algorithm
 - Learning with Random Neural Networks
 - Optimization of learning algorithms with Optuna

## Aspirations:
 - Higher performance
 - NEAT algorithm
 - Q-Learning implementation
 - Network visualization
## Training and tests

Run `python src/hexloop.py` after installing `requirements.txt`. Set
`train_params.display_interval` to 0 in `src/config.json` for headless
training. Champion playback still uses the display.

Only completed loops count toward selection. Returning immediately earns
one point. A nest counts as part of its owner's track. Automated players
reset their track after 21 consecutive failed turns.

Each neural candidate plays the same seeded starts across generations.
The network reads two rings of nearby cells, the relative nest location
and distance, track length, scores and remaining turn fraction. The last
layer must have six linear outputs. Only legal directions are ranked.
Mutation probability applies independently to each weight and bias.
The two mutation scales are Gaussian standard deviations.

Run the tests from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = "src"
$env:SDL_VIDEODRIVER = "dummy"
$env:SDL_AUDIODRIVER = "dummy"
python -m unittest discover -s tests
```

## Competitive testing

Choose **Duel (d)** in `python src/hexloop.py` to test the supplied
`models/duel.npz` against a greedy opponent and watch two example games.
Player 0 (red) is the network. Player 1 (blue) prefers cutting trails,
then returning home. Each player gets 24 decisions with the current config.

The duel network shares a 15-input, 16-hidden-unit ReLU scorer across legal
directions. Its initial weights favor reachable loops, open space and cuts.
A breadth-first search estimates the shortest route home around the player's
own track, assuming opponents can move. Training mutates the scorer against
a frozen copy of the incumbent and periodically against the greedy opponent.
Fitness averages the match outcome (+1/0/-1) plus the banked score margin
divided by the score upper bound. Separate validation starts select a
checkpoint against greedy and the initial policy.

Run these commands from the repository root. The first trains a new model.
The other commands evaluate the supplied checkpoint. Add `--watch` for replay.

```powershell
python src/competition.py --seed 42 --save challenger.npz
python src/competition.py --load models/duel.npz --opponent challenger.npz
python src/competition.py --load models/duel.npz --test-pairs 100
python src/competition.py --load models/duel.npz --test-pairs 100 --initial
python src/competition.py --load models/duel.npz --test-pairs 100 --solo
```

Each pair uses the same two cells twice, swapping policies between seats.
Half the starts are adjacent and half are sampled uniformly without replacement
within each pair. Change `--test-seed` for fresh starts. The default evaluation
seed is 20261220. The solo comparison retrains the original network headlessly
with seed 42 and the current configuration.

| Opponent | Adjacent W/D/L | Random W/D/L |
|---|---|---|
| Greedy | 11/89/0 | 98/2/0 |
| Initial duel network | 54/10/36 | 1/97/2 |
| Solo champion | 89/6/5 | 95/5/0 |

These results cover one training seed on the configured board. Adjacent
opponents can repeatedly reset each other's trails. Distant players often
both bank the maximum. The initial network already has route-planning features,
so the comparison with it best isolates the effect of self-play.

## Population coevolution

Choose **League (l)** in `python src/hexloop.py` to evaluate the saved
league champion and watch a four-player game. Red is the league model,
blue is the original duel champion, yellow is greedy and green uses the
initial action scorer.

Train a new population or compare the two supplied checkpoints on the same
layouts from the repository root.

```powershell
python src/coevolution.py --seed 42 --save my-league.npz
python src/coevolution.py --load models/league.npz --layouts 30
python src/coevolution.py --load models/duel.npz --layouts 30
```

The default run starts with 36 networks. One third are the duel champion
and its mutated copies. The rest are fresh networks. Over 25 generations,
the population progresses through solo, duel, four-player, mixed two- to
six-player games and a final stage with frequent historical opponents.
Solo rounds preserve the population when everyone reaches the score bound.

Each generation has five rounds. Players are shuffled into groups and
rotate through every seat on a shared layout. Groups use both clustered
and random starts. Guests fill incomplete groups without receiving extra
fitness. The in-memory archive holds a frozen champion from each competitive
generation. Archived opponents periodically take a seat starting in the
four-player stage. They never receive selection credit.

Competitive fitness averages 60% placement, 25% banked score and 15% margin
over the mean opponent score. Placement gives one point per opponent beaten
and half per tie, divided by opponent count. Both score terms use the
single-loop upper bound. Solo games use normalized banked score alone.
The top tenth survive and the top third supply parents. Crossover copies
whole hidden neurons with their output weights before mutation.

The saved network is the mixed or historical stage champion with the best
mean validation fitness across two-, four- and six-player tables. The test
uses a separate seed. Adjust `--population`, `--generations`, `--rounds`
or `--test-seed` to run another experiment. Add `--watch` for an exhibition.
Both checkpoint types also work with `src/competition.py`.

### League benchmark

With training seed 42, test seed 20261222 and 30 layouts per table size,
the following counts show outright first / shared first / below first.
Each layout is played once per seat. Opponents are the original duel model
for two players, plus greedy and a fresh network for four, plus another
duel model and greedy player for six.

| Players | Games | League | Original duel |
|---|---:|---:|---:|
| 2 | 60 | 14 / 31 / 15 | 12 / 36 / 12 |
| 4 | 120 | 31 / 49 / 40 | 20 / 50 / 50 |
| 6 | 180 | 35 / 74 / 71 | 18 / 85 / 77 |

These results cover one training seed and the current 24-turn board.
The two-player baseline row measures the original duel model against itself.
