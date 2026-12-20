"""Train and evaluate two-player Hexlooper policies."""
import argparse
import copy
from pathlib import Path

import numpy as np

from Game import Game
from Grid import Grid
from duel import DuelNetwork
from settings import colors, config


def greedy(game, player, legal):
    """Attack exposed trails, otherwise bank whenever possible."""
    trails = {i for p in game.players if p is not player for i in p.track}
    cells = game.grid.neighbors[player.pos]
    return sorted(np.flatnonzero(legal),
                  key=lambda i: (cells[i].ix in trails, cells[i].ix == player.nest),
                  reverse=True)


class Arena:
    def __init__(self, board=None, turns=None):
        self.board = board or config["board_config"]
        self.grid = Grid(self.board)
        self.turns = turns or config["train_params"]["move_length"]
        if len(self.grid.hexes) < 2 or self.turns < 2:
            raise ValueError("Duels require at least two cells and two turns")

    def starts(self, seed, count):
        rng = np.random.default_rng(seed)
        for i in range(count):
            a, b = rng.choice(len(self.grid.hexes), 2, replace=False)
            # Half the games start within striking distance.
            if i % 2 == 0 and self.grid.adjacent[a]:
                b = rng.choice(self.grid.adjacent[a])
            yield int(a), int(b)

    def play(self, policies, starts, watch=False):
        palette = [(190, 45, 45), (70, 160, 255), (240, 195, 55),
                   (70, 210, 165), (190, 125, 255), (255, 140, 80)]
        if not 1 <= len(policies) <= len(palette):
            raise ValueError("Expected one to six policies")
        game = Game(len(policies), self.board, grid=self.grid, starts=starts, policies=policies,
                    turn_limit=self.turns, game_mode="duel", colors=colors,
                    generation="Duel" if len(policies) == 2 else "League")
        for player, color in zip(game.players, palette):
            player.player_color = color
            player.track_color = tuple(c // 2 for c in color)
        game.run_game(display_interval=int(watch), fps=config["fps"])
        return tuple(p.score for p in game.players)

    def paired(self, candidate, opponent, starts):
        for pair in starts:
            yield self.play((candidate, opponent), pair)
            yield self.play((opponent, candidate), pair)[::-1]


def fitness(results, turns):
    scores = np.asarray(list(results))
    margins = scores[:, 0] - scores[:, 1]
    return np.mean(np.sign(margins) + margins / (turns * (turns - 1) / 2))


def train(arena, seed, generations, population, pairs):
    rng = np.random.RandomState(seed)
    initial = champion = DuelNetwork(rng)
    validation = list(arena.starts([seed, 500_000], 8))
    best_validation = -np.inf
    params = config["ne_params"]
    for gen in range(generations):
        starts = list(arena.starts(seed + gen, pairs))
        # Freeze both the opponent and the starts for the entire generation.
        opponent = greedy if gen % 4 == 0 else champion
        best = champion
        best_value = fitness(arena.paired(champion, opponent, starts), arena.turns)
        for _ in range(population - 1):
            child = copy.deepcopy(champion)
            child.mutate(params["mutation_std"], params["mutation_probability"], rng)
            value = fitness(arena.paired(child, opponent, starts), arena.turns)
            if value > best_value:
                best, best_value = child, value
        champion = best
        if (gen + 1) % 4 == 0 or gen == generations - 1:
            # Keep a checkpoint that also works against fixed opponents.
            value = sum(fitness(arena.paired(champion, rival, validation), arena.turns)
                        for rival in (initial, greedy))
            if value > best_validation:
                selected, best_validation = champion, value
    return selected


def report(arena, model, opponent, starts, label):
    scores = np.asarray(list(arena.paired(model, opponent, starts)))
    margins = scores[:, 0] - scores[:, 1]
    wins, draws, losses = (int(np.sum(x)) for x in (margins > 0, margins == 0, margins < 0))
    print(f"{label}  W/D/L {wins}/{draws}/{losses}  "
          f"mean scores {scores[:, 0].mean():.2f} vs {scores[:, 1].mean():.2f}")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def solo_champion(seed):
    from evolution import network_evolution
    from observation import observe

    state = np.random.get_state()
    try:
        np.random.seed(seed)
        model, _ = network_evolution(**dict(config["train_params"], display_interval=0),
                                     **config["ne_params"])
    finally:
        np.random.set_state(state)

    def policy(game, player, legal):
        actions = np.flatnonzero(legal)
        scores = model.forward_prop(observe(game, player)).ravel()
        return actions[np.argsort(-scores[actions])]

    return policy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=positive, default=42)
    parser.add_argument("--generations", type=positive, default=24)
    parser.add_argument("--population", type=positive, default=10)
    parser.add_argument("--pairs", type=positive, default=4)
    parser.add_argument("--test-pairs", type=positive, default=50)
    parser.add_argument("--load", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--test-seed", type=positive, default=20261220)
    rivals = parser.add_mutually_exclusive_group()
    rivals.add_argument("--opponent", type=Path)
    rivals.add_argument("--solo", action="store_true", help="Train the original solo network as opponent")
    rivals.add_argument("--initial", action="store_true", help="Play the untrained starting policy")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args(argv)
    if args.population < 2:
        parser.error("population must include at least two networks")
    if args.save and (args.save.suffix != ".npz" or args.save.exists()):
        parser.error("--save requires a new .npz file")
    arena = Arena()
    model = (DuelNetwork.load(args.load) if args.load else
             train(arena, args.seed, args.generations, args.population, args.pairs))
    if args.save:
        with args.save.open("xb") as output:
            model.save(output)
    starts = list(arena.starts([args.test_seed, 1_000_000], args.test_pairs))
    if args.solo:
        opponent, label = solo_champion(args.seed), "solo champion"
    elif args.initial:
        opponent, label = DuelNetwork(np.random.RandomState(args.seed)), "initial network"
    elif args.opponent:
        opponent, label = DuelNetwork.load(args.opponent), str(args.opponent)
    else:
        opponent, label = greedy, "greedy"
    print(f"Against {label} across {len(starts)} paired starts")
    report(arena, model, opponent, starts[::2], "Adjacent")
    if len(starts) > 1:
        report(arena, model, opponent, starts[1::2], "Random")
    if args.watch:
        for pair in starts[:2]:
            print("Replay scores", pair, arena.play((model, opponent), pair, watch=True))


if __name__ == "__main__":
    main()
