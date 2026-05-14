import numpy as np

from envs.sheepdog_env import SheepDogEnv


def evaluate_random_agent():
    """
    Agent losowy służy jako punkt odniesienia dla DQN.
    """

    env = SheepDogEnv(
        grid_size=10,
        n_sheep=3,
        max_steps=200,
        render_mode=None,
        obstacles=False
    )

    episodes = 100

    rewards = []
    success_rates = []
    steps = []

    for episode in range(1, episodes + 1):
        state, info = env.reset()

        total_reward = 0.0
        done = False

        while not done:
            action = env.action_space.sample()

            next_state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)
        success_rates.append(info["success_rate"])
        steps.append(info["steps"])

    print("Random Agent Results")
    print("--------------------")
    print(f"Average reward: {np.mean(rewards):.2f}")
    print(f"Average success rate: {np.mean(success_rates):.2f}")
    print(f"Average steps: {np.mean(steps):.2f}")

    env.close()


if __name__ == "__main__":
    evaluate_random_agent()