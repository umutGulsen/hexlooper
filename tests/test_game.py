import json
import unittest
from pathlib import Path

import pygame
import hexloop
from Game import Game


CONFIG = json.loads((Path(__file__).parents[1] / "src/config.json").read_text())


def game(count=1, **kwargs):
    return Game(count, CONFIG["board_config"], colors=hexloop.colors,
                player_starting_positions="fixed", **kwargs)


class GameTests(unittest.TestCase):
    def test_winner_and_bound(self):
        g = game(2)
        self.assertEqual(g.find_winner([10, 2]), (g.players[0], 10))
        self.assertEqual(hexloop.score_bound(8), 28)

    def test_manual_limit_and_loop(self):
        g = game(turn_limit=2, move_generation_type="manual")
        pygame.init()
        pygame.display.set_mode((700, 500))
        nest = g.hex_list[g.players[0].nest]
        neighbor = next(c for c in g.grid.neighbors[nest.ix] if c)
        for pos in [(0, 0)] + [(c.center_x, c.center_y) for c in (neighbor, nest, neighbor)]:
            pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos))
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        g.run_game(fps=1000)
        self.assertEqual((g.turn, g.players[0].score), (2, 1))
        pygame.event.clear()

    def test_unique_starts(self):
        g = Game(27, CONFIG["board_config"], colors=hexloop.colors)
        self.assertEqual(len({p.pos for p in g.players}), 27)

    def test_unfinished_track(self):
        g = game(turn_limit=1)
        g.run_game(fps=1000)
        p = g.players[0]
        self.assertGreater(p.track_score, 0)
        self.assertEqual(p.reward, 0)
        p.crash_track()
        self.assertEqual((p.track_score, p.reward), (0, 0))

    def test_grid_and_headless_game(self):
        pygame.quit()
        g = game(turn_limit=2)
        for i, neighbors in enumerate(g.grid.neighbors):
            for direction, cell in enumerate(neighbors):
                if cell:
                    self.assertEqual(g.grid.neighbors[cell.ix][(direction + 3) % 6].ix, i)
        g.run_game(display_interval=0)
        self.assertFalse(pygame.display.get_init())
        self.assertEqual(g.turn, 2)

    def test_collision_and_backtracking(self):
        g = game(2)
        first, second = g.players
        self.assertTrue(g.execute_move(0, first))
        self.assertTrue(g.execute_move(5, first))
        self.assertFalse(g.execute_move(2, first))
        self.assertTrue(g.execute_move(4, second))
        self.assertEqual(first.track, [first.pos])
        self.assertEqual(first.nest, first.pos)
        self.assertEqual(first.track_score, 0)
