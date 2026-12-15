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
