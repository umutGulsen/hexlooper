import unittest
from unittest.mock import patch

import numpy as np

from coevolution import (STAGES, match_fitness, play_round, reproduce,
                         rotated_scores, schedule, starting_cells, train)
from competition import Arena
from duel import DuelNetwork, features
from Game import Game


class LeagueTests(unittest.TestCase):
    def setUp(self):
        self.arena = Arena(turns=6)
        self.rng = np.random.default_rng(3)

    def test_fitness_and_ties(self):
        np.testing.assert_allclose(match_fitness([15, 0], 6), [1, -.15])
        np.testing.assert_allclose(match_fitness([15, 15, 0], 6),
                                   [.6 * .75 + .25 + .075] * 2 + [-.15])
        np.testing.assert_allclose(match_fitness([0] * 6, 6), [.3] * 6)
        self.assertEqual(match_fitness([3], 6)[0], .2)

    def test_multiplayer_observation(self):
        grid = self.arena.grid
        center = next(i for i, row in enumerate(grid.adjacent) if len(row) == 6)
        cells = grid.adjacent[center]
        g = Game(4, self.arena.board, grid=grid, starts=(center, *cells[1:4]), turn_limit=6)
        p = g.players[0]
        victim = g.players[3]
        victim.track.append(cells[0])
        victim.track_score = 3
        victim.score = 6
        x = features(g, p, [0])
        self.assertEqual(x[3, 0], 1)
        self.assertEqual(x[9, 0], -.4)
        self.assertEqual(x[11, 0], .2)
        self.assertTrue(g.execute_move(0, p))
        self.assertEqual(victim.track_score, 0)

    def test_rotation_keeps_scores_with_policy(self):
        with patch.object(self.arena, "play", side_effect=lambda policies, starts: policies) as play:
            result = rotated_scores(self.arena, [10, 20, 30], (0, 1, 2))
        np.testing.assert_array_equal(result, [[10, 20, 30]] * 3)
        self.assertEqual([c.args[0][0] for c in play.call_args_list], [10, 20, 30])

    def test_partial_table_and_archived_opponent(self):
        with patch.object(self.arena, "play", return_value=(0, 0, 0, 0)) as play:
            values = play_round(self.arena, list(range(7)), 4, self.rng, True, historical=99)
        np.testing.assert_allclose(values, [.3] * 7)
        self.assertEqual(play.call_count, 12)
        for call in play.call_args_list:
            seats, starts = call.args
            self.assertIn(99, seats)
            self.assertEqual(len(set(seats)), 4)
            self.assertEqual(len(set(starts)), 4)

    def test_stages_and_repeatability(self):
        stages = [row for gen in range(25) for row in schedule(gen, 25, 5)]
        self.assertEqual(set(row[0] for row in stages), set(STAGES))
        self.assertEqual({size for name, size, _ in stages if name == "mixed"}, set(range(2, 7)))
        self.assertTrue(any(history for _, _, history in stages))
        a, b = [train(self.arena, 7, 6, 5, 2) for _ in range(2)]
        for x, y in zip(a.layers, b.layers):
            np.testing.assert_array_equal(x.weights, y.weights)
            np.testing.assert_array_equal(x.biases, y.biases)

    def test_inheritance_does_not_mutate_parents(self):
        population = [DuelNetwork(self.rng) for _ in range(6)]
        before = [p.layers[0].weights.copy() for p in population]
        children = reproduce(population, list(range(6)), self.rng)
        self.assertIs(children[0], population[0])
        for i, parent in enumerate(population):
            np.testing.assert_array_equal(before[i], parent.layers[0].weights)
        for size in range(1, 7):
            starts = starting_cells(self.arena.grid, size, self.rng, True)
            scores = self.arena.play(children[:size], starts)
            self.assertEqual(len(scores), size)
