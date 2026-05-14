import os
import csv
import json

import numpy as np
import matplotlib.pyplot as plt

from envs.sheepdog_env import SheepDogEnv
from models.dqn import DQNAgent, ReplayBuffer


def load_best_hyperparameters():
    try:
        with open("results/best_hyperparameters.json", "r") as file:
            data = json.load(file)
            params = data["best_params"]

            params["epsilon_decay"] = 0.995

            return params

    except FileNotFoundError:
        return {
            "learning_rate": 0.002216807012507463,
            "gamma": 0.9493062752421517,
            "epsilon_decay": 0.995,
            "batch_size": 32,
            "hidden_dim": 64
        }


def train():
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    best_params = load_best_hyperparameters()

    print("Parametry użyte do finalnego treningu:")
    print(best_params)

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
        hidden_dim=best_params["hidden_dim"],
        learning_rate=best_params["learning_rate"],
        gamma=best_params["gamma"],
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=best_params["epsilon_decay"]
    )

    replay_buffer = ReplayBuffer(capacity=50_000)

    episodes = 800
    batch_size = best_params["batch_size"]
    target_update_frequency = 5

    rewards_history = []
    success_history = []
    steps_history = []
    sheep_history = []
    spread_history = []

    best_validation_score = -float("inf")
    best_episode = 0

    csv_path = "results/rewards.csv"

    with open(csv_path, mode="w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "total_reward",
            "steps",
            "sheep_in_goal",
            "success_rate",
            "flock_spread",
            "epsilon",
            "learning_rate",
            "is_best"
        ])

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
            agent.step_scheduler()

            if episode % target_update_frequency == 0:
                agent.update_target_network()

            rewards_history.append(total_reward)
            success_history.append(info["success_rate"])
            steps_history.append(info["steps"])
            sheep_history.append(info["sheep_in_goal"])
            spread_history.append(info["flock_spread"])

            is_best = False

            if episode % 10 == 0:
                avg_reward = float(np.mean(rewards_history[-10:]))
                avg_success = float(np.mean(success_history[-10:]))
                avg_sheep = float(np.mean(sheep_history[-10:]))
                avg_steps = float(np.mean(steps_history[-10:]))
                avg_spread = float(np.mean(spread_history[-10:]))

                validation_score = (
                    avg_success * 1200.0
                    + avg_sheep * 150.0
                    - avg_steps
                    - avg_spread * 30.0
                )

                if validation_score > best_validation_score:
                    best_validation_score = validation_score
                    best_episode = episode
                    is_best = True

                    agent.save(
                        "checkpoints/sheepdog_dqn_best.pt",
                        extra_config={
                            "best_params": best_params,
                            "best_episode": best_episode,
                            "validation_score": best_validation_score
                        }
                    )

                    print(
                        f"Nowy najlepszy model zapisany! "
                        f"Episode: {episode}, "
                        f"Validation score: {best_validation_score:.2f}"
                    )

                print(
                    f"Episode: {episode}, "
                    f"Avg reward: {avg_reward:.2f}, "
                    f"Avg success: {avg_success:.2f}, "
                    f"Avg sheep: {avg_sheep:.2f}, "
                    f"Avg steps: {avg_steps:.2f}, "
                    f"Avg spread: {avg_spread:.2f}, "
                    f"Epsilon: {agent.epsilon:.3f}, "
                    f"LR: {agent.get_learning_rate():.6f}, "
                    f"Best episode: {best_episode}"
                )

            writer.writerow([
                episode,
                total_reward,
                info["steps"],
                info["sheep_in_goal"],
                info["success_rate"],
                info["flock_spread"],
                agent.epsilon,
                agent.get_learning_rate(),
                is_best
            ])

    agent.save(
        "checkpoints/sheepdog_dqn_last.pt",
        extra_config={
            "best_params": best_params,
            "best_episode": best_episode,
            "note": "last model"
        }
    )

    if not os.path.exists("checkpoints/sheepdog_dqn_best.pt"):
        agent.save("checkpoints/sheepdog_dqn_best.pt")

    plot_training_results(
        rewards=rewards_history,
        success=success_history,
        steps=steps_history,
        sheep=sheep_history,
        spread=spread_history
    )

    print("\nTrening zakończony.")
    print(f"Najlepszy model zapisany z okolic epizodu: {best_episode}")
    print("Plik najlepszego modelu: checkpoints/sheepdog_dqn_best.pt")
    print("Plik ostatniego modelu: checkpoints/sheepdog_dqn_last.pt")

    env.close()


def plot_training_results(rewards, success, steps, sheep, spread):
    os.makedirs("results", exist_ok=True)

    plt.figure()
    plt.plot(rewards)
    plt.xlabel("Epizod")
    plt.ylabel("Suma nagród")
    plt.title("Przebieg treningu DQN")
    plt.savefig("results/training_rewards.png")
    plt.close()

    plt.figure()
    plt.plot(success)
    plt.xlabel("Epizod")
    plt.ylabel("Skuteczność")
    plt.title("Skuteczność doprowadzania owiec do zagrody")
    plt.savefig("results/training_success.png")
    plt.close()

    plt.figure()
    plt.plot(steps)
    plt.xlabel("Epizod")
    plt.ylabel("Liczba kroków")
    plt.title("Liczba kroków w epizodzie")
    plt.savefig("results/training_steps.png")
    plt.close()

    plt.figure()
    plt.plot(sheep)
    plt.xlabel("Epizod")
    plt.ylabel("Liczba owiec w zagrodzie")
    plt.title("Liczba owiec doprowadzonych do zagrody")
    plt.savefig("results/training_sheep.png")
    plt.close()

    plt.figure()
    plt.plot(spread)
    plt.xlabel("Epizod")
    plt.ylabel("Rozproszenie stada")
    plt.title("Rozproszenie stada w trakcie treningu")
    plt.savefig("results/training_spread.png")
    plt.close()


if __name__ == "__main__":
    train()