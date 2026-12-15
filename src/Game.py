from Player import Player
import numpy as np
import pygame
from Board import Board
from Grid import Grid
import copy


class Game(object):

    def __init__(self, player_count: int, board_config, generation="NA", player_starting_positions="random", move_count=0,
                 turn_limit=None, colors=None, move_generation_type="fixed", game_mode: str = "default",
                 random_player_colors=False, layer_sizes=None, base_network=None, network_update_variance=1, stagnant_network_update_variance=5,
                 layer_activation="", frozen_networks=None, ne_stagnancy=False, trial=0):

        self.grid = Grid(board_config)
        self.hex_list = self.grid.hexes
        hex_count = len(self.hex_list)
        self.players = []
        self.generation = generation
        self.move_generation_type = move_generation_type
        if player_count < 1 or not hex_count:
            raise ValueError("Need players and a nonempty board")
        if game_mode == "coexist":
            start = np.random.default_rng(trial).integers(hex_count)
            positions = [start if player_starting_positions == "random" else hex_count // 2] * player_count
        elif player_count > hex_count:
            raise ValueError("Too many players for the board")
        elif player_starting_positions == "random":
            positions = np.random.choice(hex_count, player_count, replace=False)
        else:
            positions = [(hex_count // 2 + i) % hex_count for i in range(player_count)]
        for i, pos in enumerate(positions):
            new_player = Player(player_id=i, pos=pos, random_color=random_player_colors,
                                layer_activation=layer_activation)
            if self.move_generation_type == "list":
                new_player.generate_random_moves(move_count)
            else:
                self.layer_sizes = layer_sizes
                self.base_network = base_network
                if ne_stagnancy:
                    self.network_update_variance = stagnant_network_update_variance
                else:
                    self.network_update_variance = network_update_variance

            self.players.append(new_player)

        self.turn = 0
        self.turn_limit = turn_limit if move_generation_type != "list" else move_count
        self.game_mode = game_mode
        self.frozen_networks = frozen_networks or []
        self.board_config = board_config
        self.colors = colors
        self.hex_radius = board_config["hex_radius"]

    def try_move(self, p, target):
        if target is None or target not in self.grid.neighbors[p.pos]:
            return False
        if target.ix in p.track and target.ix != p.nest:
            return False
        if self.game_mode != "coexist":
            if any(other.pos == target.ix for other in self.players):
                return False
            for other in self.players:
                if other is not p and target.ix in other.track:
                    other.crash_track()
        p.move(target.ix, self.hex_list, self.hex_radius)
        return True

    def execute_move_from_candidates(self, possible_moves, p):
        for move in possible_moves:
            target = self.grid.neighbors[p.pos][move]
            if self.try_move(p, target):
                return True
        p.consec_stalls += 1
        if p.consec_stalls > 20:
            p.crash_track()
        return False

    def execute_move(self, move, p):
        return self.execute_move_from_candidates([move], p)

    def set_up_networks(self):
        for i, p in enumerate(self.players):
            dims = {"n_hexes": len(self.hex_list),
                    "hex_state": 7,
                    "action_count": 6}
            if len(self.frozen_networks) == 0:
                p.initialize_network(dims, self.layer_sizes, self.game_mode)
                if self.base_network is not None:
                    p.network = copy.deepcopy(self.base_network)

                p.network.randomly_initialize_params(self.network_update_variance)
            else:
                p.network = copy.deepcopy(self.frozen_networks[i])

    def apply_manual_click_to_move(self, event, last_moved_player):
        target = self.grid.at_pixel(*event.pos)
        start = last_moved_player + 1
        for player in self.players[start:] + self.players[:start]:
            if self.try_move(player, target):
                self.turn += 1
                return player.id
        return last_moved_player

    def run_game(self, fps=64, display_interval=1, wait_for_user=False, show_first_frame=True):
        manual = self.move_generation_type == "manual"
        render = manual or bool(display_interval)
        if render:
            board = Board(self.board_config, self.colors, self.grid)
            pygame.display.set_caption("Hexlooper")
            clock = pygame.time.Clock()
        last_player = -1
        if self.move_generation_type == "network":
            self.set_up_networks()
        while True:
            finished = self.turn_limit is not None and self.turn >= self.turn_limit
            if render and (finished or manual or (self.turn % display_interval == 0 and (self.turn or show_first_frame))):
                board.display_game(self.players, self.generation)
                pygame.display.flip()
            if finished:
                break
            for event in pygame.event.get() if render else ():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    if manual:
                        return
                    raise SystemExit
                if manual and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    last_player = self.apply_manual_click_to_move(event, last_player)
                    if self.turn == self.turn_limit:
                        break
            if not manual:
                for p in self.players:
                    if self.move_generation_type == "network":
                        p.create_near_view_state(self.grid)
                    move = p.generate_move(self.move_generation_type, self.game_mode)
                    if self.move_generation_type == "network":
                        self.execute_move_from_candidates(move, p)
                    elif move is not None:
                        self.execute_move(move, p)
                self.turn += 1
            if render and fps < 1000:
                clock.tick(fps)
        if manual:
            self.display_scores()

    def find_winner(self, generation_rewards=None):
        scores = generation_rewards if generation_rewards is not None else [p.score for p in self.players]
        index = int(np.argmax(scores))
        return self.players[index], scores[index]

    def mutate_moves(self, move_list, mut_chance):
        for p in self.players:
            p.mutate_random_moves(move_list, per_move_mutation_chance=mut_chance)

    def display_scores(self):
        for p in self.players:
            print(f"{p.id}: {p.score} ({p.track_score})")
