import unittest

import numpy as np

from Game import Game
from Network import Network
from evolution import network_evolution, genetic_algorithm
from observation import INPUT_SIZE, observe
from settings import config


class NetworkTests(unittest.TestCase):
    def test_linear_outputs_and_mask(self):
        with self.assertRaises(ValueError):
            Network([5], INPUT_SIZE, "relu")
        g = Game(1, config["board_config"], turn_limit=8)
        p = g.players[0]
        p.initialize_network([6])
        layer = p.network.layers[-1]
        layer.weights.fill(0)
        layer.biases[:, 0] = [-4, -3, -2, -1, -6, -5]
        x = observe(g, p)
        self.assertEqual(x.shape, (INPUT_SIZE, 1))
        self.assertEqual(x[-1, 0], 1)
        moves = p.generate_move_from_network(x, [True, True, True, False, False, False])
        self.assertEqual(list(moves), [2, 1, 0])
        self.assertFalse(p.generate_move_from_network(x, [False] * 6).size)

    def test_champion_reproduces_mean(self):
        np.random.seed(42)
        params = dict(config["train_params"], generations=3, display_interval=0)
        net, record = network_evolution(**params, **config["ne_params"])
        scores = []
        for trial in range(params["trial_count_per_gen"]):
            g = Game(1, config["board_config"], turn_limit=params["move_length"],
                     move_generation_type="network", game_mode="coexist",
                     base_network=net, mutation_std=0, trial=trial)
            g.run_game(display_interval=0)
            scores.append(g.players[0].score)
        self.assertEqual(np.mean(scores), record["champion_scores"][-1])
        self.assertEqual(np.max(record["generation_scores"]), np.mean(scores))

    def test_move_list_replay(self):
        params = dict(config["train_params"], generations=2, display_interval=0)
        moves, record = genetic_algorithm(**params, **config["ga_params"])
        g = Game(1, config["board_config"], move_count=len(moves),
                 move_generation_type="list", player_starting_positions="fixed")
        g.mutate_moves(moves, 0)
        g.run_game(display_interval=0)
        self.assertEqual(g.players[0].score, record["champion_scores"][-1])
