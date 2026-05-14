import os
import json
import csv
import random
import time

import numpy as np
import torch

from envs.sheepdog_env import SheepDogEnv
from models.dqn import DQNAgent, ReplayBuffer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_params():
    """
    Losuje jeden zestaw hiperparametrów z zawężonego zakresu.

    Zakresy dobrane na podstawie Twoich dotychczasowych wyników:
    najlepsze wyniki były w okolicach:
    learning_rate ~ 0.0024 - 0.0030
    gamma ~ 0.95
    epsilon_decay ~ 0.985 - 0.990
    batch_size 32 lub 64
    hidden_dim 64 lub 128
    """

    return {
        "learning_rate": random.uniform(0.0018, 0.0033),
        "gamma": random.uniform(0.945, 0.965),
        "epsilon_decay": random.uniform(0.982, 0.992),
        "batch_size": random.choice([32, 64]),
        "hidden_dim": random.choice([64, 128])
    }


def train_short_model(params, episodes=60, early_stop=True):
    """
    Krótki trening modelu dla jednego zestawu hiperparametrów.

    Wersja przyspieszona:
    - mniej epizodów,
    - mniejszy replay buffer,
    - wcześniejsze zatrzymanie bardzo słabych konfiguracji,
    - mniejsza plansza ewaluacyjna taka sama jak finalna.
    """

    env = SheepDogEnv(
        grid_size=10,
        n_sheep=3,
        max_steps=200,
        render_mode=None,
        obstacles=False
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=params["hidden_dim"],
        learning_rate=params["learning_rate"],
        gamma=params["gamma"],
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=params["epsilon_decay"]
    )

    replay_buffer = ReplayBuffer(capacity=20_000)

    rewards = []
    success_rates = []
    steps_history = []

    batch_size = params["batch_size"]
    target_update_frequency = 10

    for episode in range(1, episodes + 1):
        state, info = env.reset()

        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            replay_buffer.push(
                state,
                action,
                reward,
                next_state,
                done
            )

            agent.train_step(replay_buffer, batch_size)

            state = next_state
            total_reward += reward

        agent.decay_epsilon()

        if episode % target_update_frequency == 0:
            agent.update_target_network()

        rewards.append(total_reward)
        success_rates.append(info["success_rate"])
        steps_history.append(info["steps"])

        # Wcześniejsze zatrzymanie słabych prób
        # Jeżeli po 30 epizodach model ma bardzo słaby wynik, nie warto go dalej liczyć.
        if early_stop and episode == 30:
            avg_success_early = float(np.mean(success_rates[-10:]))
            avg_reward_early = float(np.mean(rewards[-10:]))

            if avg_success_early < 0.05 and avg_reward_early < 500:
                env.close()
                return {
                    "score": avg_reward_early + 1000.0 * avg_success_early,
                    "avg_reward": avg_reward_early,
                    "avg_success": avg_success_early,
                    "avg_steps": float(np.mean(steps_history[-10:])),
                    "episodes_used": episode,
                    "early_stopped": True
                }

    env.close()

    # Oceniamy końcówkę treningu, bo tam agent jest już bardziej nauczony
    avg_reward = float(np.mean(rewards[-15:]))
    avg_success = float(np.mean(success_rates[-15:]))
    avg_steps = float(np.mean(steps_history[-15:]))

    # Mocniej premiujemy skuteczność niż samą nagrodę
    score = avg_reward + 1000.0 * avg_success

    return {
        "score": score,
        "avg_reward": avg_reward,
        "avg_success": avg_success,
        "avg_steps": avg_steps,
        "episodes_used": episodes,
        "early_stopped": False
    }


def save_result(params, result, trial_number):
    os.makedirs("results", exist_ok=True)

    file_path = "results/hyperparameter_optimization.csv"
    file_exists = os.path.exists(file_path)

    with open(file_path, mode="a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "trial",
                "learning_rate",
                "gamma",
                "epsilon_decay",
                "batch_size",
                "hidden_dim",
                "score",
                "avg_reward",
                "avg_success",
                "avg_steps",
                "episodes_used",
                "early_stopped"
            ])

        writer.writerow([
            trial_number,
            params["learning_rate"],
            params["gamma"],
            params["epsilon_decay"],
            params["batch_size"],
            params["hidden_dim"],
            result["score"],
            result["avg_reward"],
            result["avg_success"],
            result["avg_steps"],
            result["episodes_used"],
            result["early_stopped"]
        ])


def save_best_params(best_params, best_result):
    os.makedirs("results", exist_ok=True)

    with open("results/best_hyperparameters.json", "w") as file:
        json.dump(
            {
                "best_params": best_params,
                "best_score": best_result["score"],
                "avg_reward": best_result["avg_reward"],
                "avg_success": best_result["avg_success"],
                "avg_steps": best_result["avg_steps"]
            },
            file,
            indent=4
        )


def optimize_hyperparameters():
    """
    Szybka optymalizacja hiperparametrów metodą Random Search.

    To jest znacznie szybsze niż differential_evolution.
    """

    set_seed(42)
    os.makedirs("results", exist_ok=True)

    # Usuń stare wyniki, żeby CSV był czytelny
    csv_path = "results/hyperparameter_optimization.csv"
    if os.path.exists(csv_path):
        os.remove(csv_path)

    # Liczba testowanych zestawów
    # Możesz zwiększyć do 20, jeśli masz więcej czasu.
    n_trials = 12

    # Liczba epizodów dla jednego zestawu
    # Możesz zwiększyć do 100, jeśli chcesz dokładniejszy wynik.
    episodes_per_trial = 60

    best_params = None
    best_result = None

    start_time = time.time()

    # Dodajemy najpierw ręcznie najlepszy zestaw, który już znalazłeś
    candidate_params = [
        {
            "learning_rate": 0.002995359974782145,
            "gamma": 0.9562269140988754,
            "epsilon_decay": 0.9846094392106689,
            "batch_size": 64,
            "hidden_dim": 128
        },
        {
            "learning_rate": 0.002436687350064531,
            "gamma": 0.9520380599309001,
            "epsilon_decay": 0.9904896697053731,
            "batch_size": 32,
            "hidden_dim": 64
        }
    ]

    # Reszta zestawów losowana w dobrym zakresie
    while len(candidate_params) < n_trials:
        candidate_params.append(sample_params())

    for trial_number, params in enumerate(candidate_params, start=1):
        print("\n" + "=" * 70)
        print(f"Próba {trial_number}/{n_trials}")
        print("Testowany zestaw hiperparametrów:")
        print(params)

        result = train_short_model(
            params=params,
            episodes=episodes_per_trial,
            early_stop=True
        )

        print(
            f"Wynik: {result['score']:.2f}, "
            f"średnia nagroda: {result['avg_reward']:.2f}, "
            f"średnia skuteczność: {result['avg_success']:.2f}, "
            f"średnia liczba kroków: {result['avg_steps']:.2f}, "
            f"epizody: {result['episodes_used']}, "
            f"early_stop: {result['early_stopped']}"
        )

        save_result(params, result, trial_number)

        if best_result is None or result["score"] > best_result["score"]:
            best_result = result
            best_params = params
            save_best_params(best_params, best_result)

            print("\nNowy najlepszy zestaw!")
            print(best_params)

    total_time = time.time() - start_time

    print("\n" + "=" * 70)
    print("Zakończono optymalizację hiperparametrów.")
    print(f"Czas działania: {total_time:.2f} s")
    print("\nNajlepsze znalezione hiperparametry:")
    print(best_params)
    print("\nNajlepszy wynik:")
    print(best_result)

    save_best_params(best_params, best_result)


if __name__ == "__main__":
    optimize_hyperparameters()