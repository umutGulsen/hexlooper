import os
import optuna
import numpy as np
from evolution import genetic_algorithm, score_bound
from optuna.visualization import plot_contour
from optuna.visualization import plot_parallel_coordinate
from optuna.visualization import plot_param_importances
from optuna.visualization import plot_optimization_history


def objective(trial):
    move_length = 50
    params = {
        # "generations": trial.suggest_int("generations", 15, 40),
        # "pop_size": trial.suggest_int("pop_size", 1, 40),
        "generations": 40,
        "pop_size": 40,
        "mutation_chance": trial.suggest_float("mutation_chance", .01, .35),
        "stagnancy_length": trial.suggest_int("stagnancy_length", 1, 10),
        "stagnancy_extra_mutation_chance": trial.suggest_float("stagnancy_extra_mutation_chance", .01, .7)
    }
    state = np.random.get_state()
    scores = []
    try:
        for seed in range(3):
            np.random.seed(seed)
            _, record = genetic_algorithm(.8, move_length, 0, train_fps=10000, **params)
            scores.append(record["champion_scores"][-1])
    finally:
        np.random.set_state(state)
    return np.mean(scores) / score_bound(move_length)


def run_optimization_with_optuna(n_trials: int = 20):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0)
                                )
    study.optimize(objective, n_trials=n_trials)
    os.makedirs('optuna_results', exist_ok=True)
    file_path = 'optuna_results/optimal_params.txt'

    # Open the file in write mode and write the dictionary items as key-value pairs
    with open(file_path, 'w') as file:
        for key, value in study.best_params.items():
            file.write(f'{key}: {value}\n')

    plot_optimization_history(study).write_html("optuna_results/study_history.html")

    plot_parallel_coordinate(study).write_html("optuna_results/plot_parallel_coordinate.html")

    plot_param_importances(study).write_html("optuna_results/plot_param_importances.html")

    plot_param_importances(study, target=lambda t: t.duration.total_seconds(), target_name="duration").write_html(
        "optuna_results/plot_param_duration_impact.html")

    plot_contour(study).write_html("optuna_results/contour.html")
