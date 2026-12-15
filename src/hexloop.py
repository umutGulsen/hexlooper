import logging
import sys
import time

import pygame
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from Game import Game
from settings import config, colors
from evolution import genetic_algorithm, network_evolution, score_bound
from optimization import run_optimization_with_optuna


def visualize_scores(record):
    plt.plot(record["champion_scores"])
    plt.plot(np.mean(record["generation_scores"], axis=1))

    for g, gen_score_list in enumerate(record["generation_scores"]):
        sns.scatterplot(x=[g for _ in range(gen_score_list.shape[0])], y=gen_score_list, color="k", hue=gen_score_list,
                        legend=False)

    plt.show()


def display_ga_champion(champ_disp_count=1, **params):
    move_length = params.get("move_length")
    theoretical_max = score_bound(move_length)
    logging.info(f"Score Upper Bound: {theoretical_max}")
    best_moves, record = genetic_algorithm(**params)
    logging.info(
        f"Achieved score (% of upper bound): %{round(100 * record['champion_scores'][-1] / max(1, theoretical_max), 2)}")
    # best_moves=[_%2 for _ in range(5)]
    # print(best_moves)
    for _ in range(champ_disp_count):
        g = Game(player_count=1,
                 generation="CHAMP",
                 player_starting_positions="fixed",
                 board_config=config["board_config"],
                 move_count=move_length,
                 move_generation_type="list",
                 colors=colors)

        g.mutate_moves(best_moves, mut_chance=0)
        g.run_game(fps=5, display_interval=1, wait_for_user=False)
        time.sleep(1)

    while True:
        re = input("Rewatch? (y/n)")
        if re == "y":
            for _ in range(champ_disp_count):
                g = Game(player_count=1,
                         generation="CHAMP",
                         player_starting_positions="fixed",
                         board_config=config["board_config"],
                         move_count=move_length,
                         move_generation_type="list",
                         colors=colors)

                g.mutate_moves(best_moves, mut_chance=0)
                g.run_game(fps=5, display_interval=1, wait_for_user=False)
                time.sleep(1)
        else:
            break

    pygame.quit()
    visualize_scores(record)


def display_ne_champion(champ_disp_count=1, **params):
    move_length = params.get("move_length")
    theoretical_max = score_bound(move_length)
    logging.info(f"Score Upper Bound: {theoretical_max}")
    best_network, record = network_evolution(**params)
    logging.info(
        f"Achieved score (% of upper bound): %{round(100 * record['champion_scores'][-1] / max(1, theoretical_max), 2)}")
    # best_moves=[_%2 for _ in range(5)]
    # print(best_moves)
    for t in range(champ_disp_count):
        g = Game(player_count=1,
                 generation="CHAMP",
                 player_starting_positions="random",
                 board_config=config["board_config"],
                 turn_limit=move_length,
                 move_generation_type="network",
                 game_mode="coexist",
                 base_network=best_network,
                 network_update_variance=0,
                 colors=colors,
                 trial=t)

        # g.players[0].network = best_network
        g.run_game(fps=config["fps"], display_interval=1, wait_for_user=False)
        # time.sleep(2)
    pass

    while True:
        re = input("Rewatch? (y/n)")
        if re == "y":
            for t in range(champ_disp_count):
                g = Game(player_count=1,
                         generation="CHAMP",
                         player_starting_positions="random",
                         board_config=config["board_config"],
                         turn_limit=move_length,
                         move_generation_type="network",
                         game_mode="coexist",
                         base_network=best_network,
                         network_update_variance=0,
                         colors=colors,
                         trial=t)
                g.run_game(fps=config["fps"], display_interval=1, wait_for_user=False)
        else:
            break
    pygame.quit()
    visualize_scores(record)


def main():
    logging.basicConfig(level=logging.INFO)
    print("### WELCOME TO HEXLOOPER ###")
    print("### CHOOSE THE GAME MODE... ###")
    print(
        "Profiling (p) - Just Play (j) - Random Evolution (r) - Neural Network Evolution (n) - Hyperparameter Optimization (h)")
    while True:
        mode = input("")
        if mode not in ["p", "j", "r", "n", "h"]:
            print("Choose a valid mode")
            continue
        else:
            if mode == "p":
                import cProfile
                profiler = cProfile.Profile()
                profiler.runcall(network_evolution, **config["ne_params"], **config["train_params"])
                profiler.print_stats("tottime")
            elif mode == "j":
                player_count = input("Choose player count: ")
                game_params = {"player_count": int(player_count),
                               "player_starting_positions": "random",
                               "board_config": config["board_config"],
                               "turn_limit": 10,
                               "move_generation_type": "manual",
                               "game_mode": "just_play",
                               "colors": colors,
                               "random_player_colors": True,
                               }
                print(f"Game is running with following parameters:")
                for key, value in game_params.items():
                    print(f"{key}: {value}")
                g = Game(**game_params)
                g.run_game(fps=10, display_interval=1, wait_for_user=True)
            elif mode == "r":
                display_ga_champion(champ_disp_count=10, **config["ga_params"], **config["train_params"])
            elif mode == "n":
                display_ne_champion(champ_disp_count=10, **config["ne_params"], **config["train_params"])
            elif mode == "h":
                run_optimization_with_optuna()
            break
    pygame.quit()
    sys.exit()


if __name__ == '__main__':
    main()
