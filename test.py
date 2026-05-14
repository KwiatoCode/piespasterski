import os
import time
import pygame
import torch

from envs.sheepdog_env import SheepDogEnv
from models.dqn import DQNAgent


def handle_pygame_events():
    if not pygame.get_init():
        return True

    if not pygame.display.get_init():
        return True

    try:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
    except pygame.error:
        return True

    return True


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


def test():
    model_path = choose_model_path()

    print(f"Wczytuję model: {model_path}")

    env = SheepDogEnv(
        grid_size=10,
        n_sheep=3,
        max_steps=200,
        render_mode="human",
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

    episodes = 5
    running = True

    try:
        for episode in range(1, episodes + 1):
            if not running:
                break

            state, info = env.reset()

            total_reward = 0.0
            done = False

            print(f"\nStart test episode: {episode}")

            env.render()
            time.sleep(0.2)

            while not done and running:
                running = handle_pygame_events()

                if not running:
                    break

                action = agent.select_action(state)

                next_state, reward, terminated, truncated, info = env.step(action)

                state = next_state
                total_reward += reward

                done = terminated or truncated

                env.render()
                time.sleep(0.02)

            if running:
                env.render()

                print(
                    f"Test episode: {episode}, "
                    f"reward: {total_reward:.2f}, "
                    f"sheep in goal: {info['sheep_in_goal']}, "
                    f"success rate: {info['success_rate']:.2f}, "
                    f"spread: {info['flock_spread']:.2f}, "
                    f"steps: {info['steps']}"
                )

                pause_start = time.time()
                while time.time() - pause_start < 1.0 and running:
                    running = handle_pygame_events()
                    env.render()
                    time.sleep(0.02)

    except KeyboardInterrupt:
        print("\nTest przerwany przez użytkownika.")

    finally:
        env.close()


if __name__ == "__main__":
    test()