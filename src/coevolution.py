"""Population coevolution on shared Hexlooper boards."""
import argparse
import copy
from pathlib import Path

import numpy as np

from competition import Arena, greedy, positive
from duel import DuelNetwork
from settings import config


STAGES = ("solo", "duel", "four", "mixed", "history")
BASELINE = Path(__file__).resolve().parents[1] / "models" / "duel.npz"


def match_fitness(scores, turns):
    """Average placement against peers, banked points and mean score margin."""
    scores = np.asarray(scores, dtype=float)
    normalized = scores / (turns * (turns - 1) / 2)
    if len(scores) == 1:
        return normalized
    differences = scores[:, None] - scores
    placement = 0.5 + np.sign(differences).sum(axis=1) / (2 * (len(scores) - 1))
    margin = (normalized * len(scores) - normalized.sum()) / (len(scores) - 1)
    return .60 * placement + .25 * normalized + .15 * margin


def starting_cells(grid, size, rng, close):
    if not close:
        return tuple(rng.choice(len(grid.hexes), size, replace=False))
    cells = [int(rng.integers(len(grid.hexes)))]
    frontier = set(grid.adjacent[cells[0]])
    while len(cells) < size:
        if not frontier:
            raise ValueError("Board has too few connected cells")
        cell = int(rng.choice(sorted(frontier)))
        cells.append(cell)
        frontier.update(grid.adjacent[cell])
        frontier.difference_update(cells)
    return tuple(cells)


def rotated_scores(arena, policies, starts):
    """Rows are games, columns follow the original policy order."""
    results = []
    for offset in range(len(policies)):
        order = policies[offset:] + policies[:offset]
        scores = arena.play(order, starts)
        results.append(np.roll(scores, offset))
    return np.asarray(results)


def play_round(arena, population, size, rng, close, historical=None):
    """Every individual receives one scored rotation on the same layout."""
    width = size - int(historical is not None)
    order = rng.permutation(len(population)).tolist()
    starts = starting_cells(arena.grid, size, rng, close)
    values = np.empty(len(population))
    for i in range(0, len(order), width):
        group = order[i:i + width]
        # Fill the last table with unscored guests from earlier tables.
        seats = group + order[:width - len(group)]
        policies = [population[j] for j in seats]
        if historical is not None:
            policies.append(historical)
        results = rotated_scores(arena, policies, starts)
        fitness = np.mean([match_fitness(row, arena.turns) for row in results], axis=0)
        values[group] = fitness[:len(group)]
    return values


def reproduce(population, ranking, rng):
    """Keep elites and inherit complete hidden neurons with their output weights."""
    params = config["ne_params"]
    parents = [population[i] for i in ranking[:max(2, len(population) // 3)]]
    children = parents[:max(1, len(population) // 10)]
    while len(children) < len(population):
        a, b = rng.choice(len(parents), 2, replace=False)
        child = copy.deepcopy(parents[a])
        hidden, output = child.layers
        other_hidden, other_output = parents[b].layers
        mask = rng.random(len(hidden.biases)) < .5
        hidden.weights[mask] = other_hidden.weights[mask]
        hidden.biases[mask] = other_hidden.biases[mask]
        output.weights[:, mask] = other_output.weights[:, mask]
        child.mutate(params["mutation_std"], params["mutation_probability"], rng)
        children.append(child)
    return children


def schedule(generation, generations, rounds):
    stage = STAGES[generation * len(STAGES) // generations]
    fixed = {"solo": 1, "duel": 2, "four": 4}
    for i in range(rounds):
        size = fixed.get(stage, 2 + (generation * rounds + i) % 5)
        historical = (stage == "history" and i > 0) or (
            stage in ("four", "mixed") and generation % 2 == 0 and i == rounds - 1)
        yield stage, size, historical


def benchmark(arena, model, seed, layouts):
    """Use identical opposition and seat rotations for all checkpoint comparisons."""
    rng = np.random.default_rng(seed)
    baseline = DuelNetwork.load(BASELINE)
    rivals = [baseline, greedy, DuelNetwork(np.random.default_rng(17)), baseline, greedy]
    for size in (2, 4, 6):
        policies = [model] + rivals[:size - 1]
        scores = np.vstack([rotated_scores(arena, policies,
                            starting_cells(arena.grid, size, rng, i % 2 == 0))
                            for i in range(layouts)])
        fitness = np.mean([match_fitness(row, arena.turns)[0] for row in scores])
        yield size, fitness, scores


def train(arena, seed=42, population_size=36, generations=25, rounds=5, verbose=False):
    if population_size < 6 or generations < 5 or rounds < 2 or len(arena.grid.hexes) < 6:
        raise ValueError("Need 6 players, 5 generations, 2 rounds and 6 board cells at minimum")
    rng = np.random.default_rng(seed)
    population = [DuelNetwork(rng) for _ in range(population_size)]
    # Mix fresh policies with descendants of the existing duel champion.
    population[0] = DuelNetwork.load(BASELINE)
    for i in range(1, population_size // 3):
        population[i] = copy.deepcopy(population[0])
        params = config["ne_params"]
        population[i].mutate(params["mutation_std"], params["mutation_probability"], rng)
    archive = []
    best_value = -np.inf
    for gen in range(generations):
        values = []
        for i, (stage, size, historical) in enumerate(schedule(gen, generations, rounds)):
            rival = archive[rng.integers(len(archive))] if historical else None
            values.append(play_round(arena, population, size, rng, (gen + i) % 2 == 0, rival))
        means = np.mean(values, axis=0)
        ranking = np.lexsort((rng.random(population_size), -means))
        champion = population[ranking[0]]
        if stage != "solo":
            archive.append(copy.deepcopy(champion))
        if stage in ("mixed", "history"):
            validation = np.mean([v for _, v, _ in benchmark(arena, champion, [seed, 1], 8)])
            if validation > best_value:
                selected, best_value = champion, validation
        if verbose:
            print(f"Generation {gen + 1:2}  {stage:8}  best {means.max():.3f}  "
                  f"mean {means.mean():.3f}  archived {len(archive)}", flush=True)
        # Retain the solo population when the whole group has already mastered the layouts.
        if stage == "solo" and means.min() == 1:
            continue
        if gen + 1 < generations:
            population = reproduce(population, ranking, rng)
    return selected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=positive, default=36)
    parser.add_argument("--generations", type=positive, default=25)
    parser.add_argument("--rounds", type=positive, default=5)
    parser.add_argument("--seed", type=positive, default=42)
    parser.add_argument("--test-seed", type=positive, default=20261222)
    parser.add_argument("--layouts", type=positive, default=10)
    parser.add_argument("--watch", action="store_true")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--load", type=Path)
    checkpoint.add_argument("--save", type=Path)
    args = parser.parse_args(argv)
    if args.save and (args.save.suffix != ".npz" or args.save.exists()):
        parser.error("--save requires a new .npz file")
    arena = Arena()
    if args.load:
        model = DuelNetwork.load(args.load)
    else:
        try:
            model = train(arena, args.seed, args.population, args.generations, args.rounds, True)
        except ValueError as error:
            parser.error(str(error))
        if args.save:
            with args.save.open("xb") as output:
                model.save(output)
    for size, fitness, scores in benchmark(arena, model, [args.test_seed, 2], args.layouts):
        margin = scores[:, 0] - scores[:, 1:].max(axis=1)
        print(f"{size} players  first/shared/behind {sum(margin > 0)}/{sum(margin == 0)}/"
              f"{sum(margin < 0)}  mean score {scores[:, 0].mean():.2f}  fitness {fitness:.3f}")
    if args.watch:
        policies = [model, DuelNetwork.load(BASELINE), greedy, DuelNetwork(np.random.default_rng(17))]
        starts = starting_cells(arena.grid, 4, np.random.default_rng([args.test_seed, 3]), True)
        print("Exhibition scores", arena.play(policies, starts, watch=True))


if __name__ == "__main__":
    main()
