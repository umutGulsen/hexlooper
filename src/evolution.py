import copy
import logging
import numpy as np

from Game import Game
from settings import config, colors


def score_bound(move_length):
    return move_length * (move_length - 1) // 2


def genetic_algorithm(initial_mutation_chance: float, move_length: int, display_interval: int, train_fps: int = 4096,
                      **params):
    generations = params.get("generations")
    pop_size = params.get("pop_size")
    mutation_chance = params.get("mutation_chance")

    stagnancy_length = params.get("stagnancy_length")
    stagnancy_extra_mutation_chance = params.get("stagnancy_extra_mutation_chance")

    record = {}
    generation_scores = np.zeros((generations, pop_size))
    champion_scores = np.zeros(generations)
    champ_score = -1
    champ_moves = ((np.random.rand(move_length) * 6).astype(int))

    for gen in range(generations):
        logging.info(f"Started Generation {gen}")
        g = Game(player_count=pop_size,
                 generation=gen,
                 player_starting_positions="fixed",
                 board_config=config["board_config"],
                 move_count=move_length,
                 move_generation_type="list",
                 game_mode="coexist",
                 colors=colors,
                 random_player_colors=True)

        if gen == 0:
            g.mutate_moves(champ_moves, mut_chance=initial_mutation_chance)
        else:
            enough_gens_to_measure_stagnancy = gen >= stagnancy_length
            if enough_gens_to_measure_stagnancy:
                scores_stagnant = champion_scores[gen - stagnancy_length] == champion_scores[gen - 1]
                if scores_stagnant:
                    g.mutate_moves(champ_moves, mut_chance=mutation_chance + stagnancy_extra_mutation_chance)
                    logging.info(f"Stagnancy detected in Gen {gen}!")
                else:
                    g.mutate_moves(champ_moves, mut_chance=mutation_chance)
            else:
                g.mutate_moves(champ_moves, mut_chance=mutation_chance)

        g.run_game(fps=train_fps, display_interval=display_interval)
        generation_scores[gen, :] = [p.score for p in g.players]
        gen_champ, best_score = g.find_winner()
        if best_score > champ_score:
            champ_score = best_score
            champ_moves = copy.deepcopy(gen_champ.static_move_list)
        champion_scores[gen] = champ_score
        logging.info(f"Finished Generation {gen} with score: {best_score:0f} / Last Champ: {champ_score:0f}")
        record["champion_scores"] = champion_scores
        record["generation_scores"] = generation_scores
    return champ_moves, record


def network_evolution(generations: int, pop_size: int, layer_sizes: list, move_length: int, display_interval: int,
                      train_fps: int = 4096, trial_count_per_gen=1, **params):
    theoretical_max = score_bound(move_length)
    record = {}
    generation_scores = np.zeros((generations, pop_size))
    generation_rewards = np.zeros((generations, pop_size))
    champion_scores = np.zeros(generations)
    champ_score = -1
    champ_network = None
    stagnancy_length = 30
    stagnancy_extra_var = 5
    for gen in range(generations):
        trial_scores = np.zeros((trial_count_per_gen, pop_size))
        trial_rewards = np.zeros((trial_count_per_gen, pop_size))
        frozen_networks = []
        if gen > stagnancy_length:
            scores_stagnant = champion_scores[gen - stagnancy_length - 1] == champion_scores[gen - 1]
        else:
            scores_stagnant = False
        if scores_stagnant:
            logging.info(f"Stagnancy detected in Gen {gen}!")
        for trial in range(trial_count_per_gen):
            logging.info(f"Started Generation {gen} - Trial {trial}")
            g = Game(player_count=pop_size,
                     generation=gen,
                     turn_limit=move_length,
                     board_config=config["board_config"],
                     move_generation_type="network",
                     game_mode="coexist",
                     colors=colors,
                     random_player_colors=True,
                     layer_sizes=layer_sizes,
                     base_network=champ_network,
                     frozen_networks=frozen_networks,
                     ne_stagnancy=scores_stagnant,
                     trial=trial,
                     **params)
            g.run_game(fps=train_fps, display_interval=display_interval)
            if trial == 0:
                frozen_networks = [p.network for p in g.players]
            trial_scores[trial, :] = [p.score for p in g.players]
            trial_rewards[trial, :] = [p.reward for p in g.players]

        generation_scores[gen, :] = np.mean(trial_scores, axis=0)
        generation_rewards[gen, :] = np.mean(trial_rewards, axis=0)

        gen_champ, best_score = g.find_winner(generation_rewards[gen, :])
        best_score = generation_scores[gen, generation_rewards[gen, :].argmax()]
        # best_score += gen_champ.track_score / 5

        if best_score > champ_score:
            champ_score = best_score
            champ_network = copy.deepcopy(gen_champ.network)
        champion_scores[gen] = champ_score
        logging.info(f"Finished Generation {gen} with score: {best_score} / Last Champ: {champ_score}")
        record["champion_scores"] = champion_scores
        record["generation_scores"] = generation_scores
        if champ_score >= theoretical_max:
            logging.info("Score Upper Bound Achieved!!")
            record = {key: values[:gen + 1] for key, values in record.items()}
            break
    return champ_network, record
