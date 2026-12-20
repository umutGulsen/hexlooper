import io
import unittest
from unittest.mock import patch

import numpy as np

from competition import Arena, fitness, greedy, train
from duel import DuelNetwork, return_distances
from Game import Game
from settings import config


class CompetitionTests(unittest.TestCase):
    def setUp(self):
        self.arena = Arena(turns=8)

    def test_paired_swaps_players_and_preserves_scores(self):
        first = DuelNetwork()
        with patch.object(self.arena, "play", side_effect=[(3, 1), (2, 6)]) as play:
            results = list(self.arena.paired(first, greedy, [(2, 5)]))
        self.assertEqual(results, [(3, 1), (6, 2)])
        self.assertEqual(play.call_args_list[1].args, ((greedy, first), (2, 5)))
        self.assertEqual(fitness([(1, 1)], 8), 0)

    def test_distinct_starts(self):
        with self.assertRaises(ValueError):
            self.arena.play((greedy, greedy), (1, 1))
        starts = list(self.arena.starts(42, 10))
        self.assertEqual(starts, list(self.arena.starts(42, 10)))
        for a, b in starts[::2]:
            self.assertIn(b, self.arena.grid.adjacent[a])

    def test_route_around_own_track(self):
        g = Game(2, config["board_config"], starts=(0, 1))
        p = g.players[0]
        blocked = g.grid.adjacent[0][0]
        p.move(blocked)
        distances = return_distances(g.grid, p, [blocked, 0], 2)
        self.assertNotIn(blocked, distances)
        self.assertEqual(distances[0], 0)

    def test_reproducible_training_and_checkpoint(self):
        net = train(self.arena, 12, 2, 3, 2)
        repeat = train(self.arena, 12, 2, 3, 2)
        stream = io.BytesIO()
        net.save(stream)
        stream.seek(0)
        restored = DuelNetwork.load(stream)
        for other in (repeat, restored):
            for a, b in zip(net.layers, other.layers):
                np.testing.assert_array_equal(a.weights, b.weights)
                np.testing.assert_array_equal(a.biases, b.biases)
        starts = list(self.arena.starts(5, 4))
        self.assertEqual(list(self.arena.paired(net, greedy, starts)),
                         list(self.arena.paired(restored, greedy, starts)))

    def test_only_legal_moves(self):
        g = Game(2, config["board_config"], starts=(0, 1), turn_limit=8)
        net = DuelNetwork()
        self.assertEqual(list(net(g, g.players[0], [False] * 6)), [])
        legal = [g.is_legal(g.players[0], c) for c in g.grid.neighbors[0]]
        self.assertCountEqual(net(g, g.players[0], legal), np.flatnonzero(legal))
