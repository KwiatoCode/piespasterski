import os
import csv
import numpy as np
import torch

from envs.sheepdog_env import SheepDogEnv
from models.dqn import DQNAgent


def choose_model_path():
    best_model_path = "checkpoints/sheepdog_dqn_best.pt"
    last_model_path = "checkpoints/sheepdog_dqn_last.pt"
    old_model_path = "checkpoints/sheepdog_dqn.pt"

    if os.path.exists(best_model_path):
        return best_model_path

    if os.path.exists(last_model_path):
        return last_model_path

    return old_model_path


def read_checkpoint_config(model_path):
    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return {
            "hidden_dim": checkpoint.get("hidden_dim", 128)
        }

    first_weight = checkpoint["network.0.weight"]
    hidden_dim = first_weight.shape[0]

    return {
        "hidden_dim": hidden_dim
    }


def evaluate():
    os.makedirs("results", exist_ok=True)

    model_path = choose_model_path()
    print(f"Wczytuję model: {model_path}")

    env = SheepDogEnv(
        grid_size=10,
        n_sheep=3,
        max_steps=200,
        render_mode=None,
        obstacles=False
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    config = read_checkpoint_config(model_path)

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=config["hidden_dim"]
    )

    agent.load(model_path)
    agent.epsilon = 0.0

    episodes = 100

    rewards = []
    success_rates = []
    sheep_in_goal_list = []
    steps_list = []
    spread_list = []
    full_successes = 0

    csv_path = "results/evaluation.csv"

    with open(csv_path, mode="w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "reward",
            "sheep_in_goal",
            "success_rate",
            "steps",
            "flock_spread",
            "full_success"
        ])

        for episode in range(1, episodes + 1):
            state, info = env.reset()

            total_reward = 0.0
            done = False

            while not done:
                action = agent.select_action(state)

                next_state, reward, terminated, truncated, info = env.step(action)

                state = next_state
                total_reward += reward

                done = terminated or truncated

            full_success = int(info["sheep_in_goal"] == env.n_sheep)

            if full_success:
                full_successes += 1

            rewards.append(total_reward)
            success_rates.append(info["success_rate"])
            sheep_in_goal_list.append(info["sheep_in_goal"])
            steps_list.append(info["steps"])
            spread_list.append(info["flock_spread"])

            writer.writerow([
                episode,
                total_reward,
                info["sheep_in_goal"],
                info["success_rate"],
                info["steps"],
                info["flock_spread"],
                full_success
            ])

    env.close()

    print("\nEvaluation results")
    print("------------------")
    print(f"Episodes: {episodes}")
    print(f"Average reward: {np.mean(rewards):.2f}")
    print(f"Average success rate: {np.mean(success_rates):.2f}")
    print(f"Average sheep in goal: {np.mean(sheep_in_goal_list):.2f} / 3")
    print(f"Average steps: {np.mean(steps_list):.2f}")
    print(f"Average flock spread: {np.mean(spread_list):.2f}")
    print(f"Full successes: {full_successes}/{episodes}")
    print(f"Full success rate: {full_successes / episodes:.2f}")
    print(f"Results saved to: {csv_path}")


if __name__ == "__main__":
    evaluate()