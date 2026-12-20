"""Shared action scorer for solo and multiplayer games."""
import numpy as np

from Layer import Layer


def return_distances(grid, player, targets, budget):
    """Shortest routes around our own trail. Opponents can move next turn."""
    blocked = set(player.track)
    distances = {player.nest: 0}
    frontier = [player.nest]
    unseen = set(targets) - distances.keys()
    for depth in range(1, budget + 1):
        if not unseen or not frontier:
            break
        following = []
        for cell in frontier:
            for nxt in grid.adjacent[cell]:
                if nxt not in blocked and nxt not in distances:
                    distances[nxt] = depth
                    following.append(nxt)
                    unseen.discard(nxt)
        frontier = following
    return distances


def features(game, player, actions):
    opponents = [p for p in game.players if p is not player]
    grid = game.grid
    targets = [grid.neighbors[player.pos][i].ix for i in actions]
    budget = game.turn_limit - game.turn - 1
    distances = return_distances(grid, player, targets, budget)
    threat = {i for p in opponents for i in grid.adjacent[p.pos]}
    trails = {i: p for p in opponents for i in p.track}
    leader = max((p.score for p in opponents), default=0)
    max_track = max((p.track_score for p in opponents), default=0)
    exposed = any(i in threat and i != player.pos for i in player.track)
    scale = max(1, game.turn_limit * (game.turn_limit - 1) / 2)
    nests = [grid.hexes[p.nest].axial for p in opponents]
    rows = []
    for target in targets:
        home = target == player.nest
        mobility = sum(i not in player.track or i == player.nest for i in grid.adjacent[target])
        victim = trails.get(target)
        q, r = grid.hexes[target].axial
        enemy_distance = min((max(abs(q - x), abs(r - y), abs(q + r - x - y))
                              for x, y in nests), default=np.inf)
        rows.append([target not in distances, home, mobility / 6, victim is not None,
                     target in threat, distances.get(target, 0) / game.turn_limit,
                     budget / game.turn_limit, player.track_score / scale,
                     max_track / scale, (player.score - leader) / scale,
                     exposed, victim.track_score / scale if victim else 0,
                     1 / (1 + enemy_distance), home and exposed,
                     sum(i in trails for i in grid.adjacent[target]) / 6])
    return np.asarray(rows, dtype=float).T


class DuelNetwork:
    """Apply the same small MLP to every legal direction in a single batch."""
    def __init__(self, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        self.layers = [Layer(15, 16, "relu", rng), Layer(16, 1, "linear", rng)]
        hidden, output = self.layers
        # Start with a preference for viable long loops and cutting enemy tracks.
        hidden.weights[:6] = np.eye(6, 15)
        output.weights[0, :6] = [-12, -3, 1, 2, -0.5, 1]
        output.weights[0, 6:] *= 0.1

    def __call__(self, game, player, legal):
        actions = np.flatnonzero(legal)
        if len(actions) < 2:
            return actions
        x = features(game, player, actions)
        for layer in self.layers:
            x = layer.forward_prop(x)
        return actions[np.argsort(-x.ravel(), kind="stable")]

    def mutate(self, std, probability, rng):
        for layer in self.layers:
            layer.mutate(std, probability, rng)

    def save(self, path):
        np.savez(path, **{f"{name}_{i}": getattr(layer, name)
                         for i, layer in enumerate(self.layers) for name in ("weights", "biases")})

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path, allow_pickle=False) as data:
            for i, layer in enumerate(model.layers):
                for name in ("weights", "biases"):
                    array = data[f"{name}_{i}"]
                    if array.shape != getattr(layer, name).shape or not np.isfinite(array).all():
                        raise ValueError("Invalid duel network parameters")
                    setattr(layer, name, array)
        return model
