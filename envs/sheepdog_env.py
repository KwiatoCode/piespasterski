import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame


class SheepDogEnv(gym.Env):
    """
    Środowisko Gymnasium:
    Pies pasterski ma za zadanie zagonić owce do zagrody.

    Poprawki:
    - owce nie blokują się łatwo przy krawędziach,
    - owce mogą poruszać się wzdłuż ścian,
    - funkcja nagrody premiuje zmniejszanie rozproszenia stada,
    - agent jest karany za brakujące owce po limicie kroków.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 10
    }

    def __init__(
        self,
        grid_size=10,
        n_sheep=3,
        max_steps=200,
        render_mode=None,
        obstacles=False
    ):
        super().__init__()

        self.grid_size = grid_size
        self.n_sheep = n_sheep
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.use_obstacles = obstacles

        self.action_space = spaces.Discrete(5)

        obs_size = 2 + 2 * self.n_sheep + 2 + self.n_sheep

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_size,),
            dtype=np.float32
        )

        self.dog_pos = None
        self.sheep_pos = None
        self.sheep_in_goal = None
        self.steps = 0

        self.goal_cells = [
            (self.grid_size - 2, 0),
            (self.grid_size - 1, 0),
            (self.grid_size - 2, 1),
            (self.grid_size - 1, 1)
        ]

        self.goal_center = np.array(
            [self.grid_size - 1.5, 0.5],
            dtype=np.float32
        )

        self.obstacle_cells = []
        if self.use_obstacles:
            self.obstacle_cells = [
                (4, 4),
                (4, 5),
                (5, 4)
            ]

        self.window_size = 600
        self.window = None
        self.clock = None
        self.font = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.steps = 0
        self.dog_pos = np.array([1, self.grid_size - 2], dtype=np.int32)

        self.sheep_pos = []
        used_positions = {tuple(self.dog_pos)}

        for _ in range(self.n_sheep):
            while True:
                x = self.np_random.integers(1, self.grid_size - 3)
                y = self.np_random.integers(2, self.grid_size - 2)
                pos = (int(x), int(y))

                if (
                    pos not in used_positions
                    and pos not in self.goal_cells
                    and pos not in self.obstacle_cells
                ):
                    self.sheep_pos.append(np.array(pos, dtype=np.int32))
                    used_positions.add(pos)
                    break

        self.sheep_pos = np.array(self.sheep_pos, dtype=np.int32)
        self.sheep_in_goal = np.zeros(self.n_sheep, dtype=np.float32)

        return self._get_obs(), self._get_info()

    def step(self, action):
        self.steps += 1

        previous_distance = self._average_sheep_distance_to_goal()
        previous_spread = self._flock_spread()
        previous_in_goal = self.sheep_in_goal.copy()

        self._move_dog(action)
        self._move_sheep()
        self._update_sheep_goal_status()

        current_distance = self._average_sheep_distance_to_goal()
        current_spread = self._flock_spread()

        reward = self._calculate_reward(
            previous_distance=previous_distance,
            current_distance=current_distance,
            previous_spread=previous_spread,
            current_spread=current_spread,
            previous_in_goal=previous_in_goal
        )

        terminated = bool(np.all(self.sheep_in_goal == 1.0))
        truncated = self.steps >= self.max_steps

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _move_dog(self, action):
        movement = {
            0: np.array([0, -1], dtype=np.int32),
            1: np.array([0, 1], dtype=np.int32),
            2: np.array([-1, 0], dtype=np.int32),
            3: np.array([1, 0], dtype=np.int32),
            4: np.array([0, 0], dtype=np.int32)
        }

        new_pos = self.dog_pos + movement[int(action)]

        if self._is_valid_position(new_pos):
            self.dog_pos = new_pos

    def _move_sheep(self):
        """
        Ulepszony ruch owiec.

        Owca wybiera najlepszy możliwy ruch:
        - oddala się od psa,
        - lekko preferuje kierunek w stronę zagrody,
        - unika krawędzi,
        - unika kolizji z inną owcą.
        """

        reaction_radius = 3.0

        possible_moves = [
            np.array([0, 0], dtype=np.int32),
            np.array([0, -1], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            np.array([-1, 0], dtype=np.int32),
            np.array([1, 0], dtype=np.int32)
        ]

        for i in range(self.n_sheep):
            if self.sheep_in_goal[i] == 1.0:
                continue

            sheep = self.sheep_pos[i]
            distance_to_dog = np.linalg.norm(sheep - self.dog_pos)

            if distance_to_dog > reaction_radius or distance_to_dog == 0:
                continue

            best_move = np.array([0, 0], dtype=np.int32)
            best_score = -float("inf")

            for move in possible_moves:
                new_pos = sheep + move

                if not self._is_valid_position(new_pos):
                    continue

                new_distance_to_dog = np.linalg.norm(new_pos - self.dog_pos)

                old_distance_to_goal = np.linalg.norm(
                    sheep.astype(np.float32) - self.goal_center
                )
                new_distance_to_goal = np.linalg.norm(
                    new_pos.astype(np.float32) - self.goal_center
                )

                goal_improvement = old_distance_to_goal - new_distance_to_goal
                edge_penalty = self._edge_penalty(new_pos)

                collision_penalty = 0.0
                for j in range(self.n_sheep):
                    if j != i and np.array_equal(new_pos, self.sheep_pos[j]):
                        collision_penalty = 3.0

                score = (
                    2.0 * new_distance_to_dog
                    + 0.8 * goal_improvement
                    - 1.2 * edge_penalty
                    - collision_penalty
                )

                if score > best_score:
                    best_score = score
                    best_move = move

            self.sheep_pos[i] = sheep + best_move

    def _edge_penalty(self, pos):
        x, y = int(pos[0]), int(pos[1])

        min_distance_to_edge = min(
            x,
            self.grid_size - 1 - x,
            y,
            self.grid_size - 1 - y
        )

        if min_distance_to_edge == 0:
            return 2.0

        if min_distance_to_edge == 1:
            return 0.8

        return 0.0

    def _update_sheep_goal_status(self):
        for i in range(self.n_sheep):
            if tuple(self.sheep_pos[i]) in self.goal_cells:
                self.sheep_in_goal[i] = 1.0

    def _calculate_reward(
        self,
        previous_distance,
        current_distance,
        previous_spread,
        current_spread,
        previous_in_goal
    ):
        reward = -0.2

        if current_distance < previous_distance:
            reward += 2.0
        elif current_distance > previous_distance:
            reward -= 2.0

        if current_spread < previous_spread:
            reward += 1.5
        elif current_spread > previous_spread:
            reward -= 1.0

        newly_entered = np.sum(self.sheep_in_goal - previous_in_goal)

        reward += 70.0 * newly_entered
        reward += 3.0 * np.sum(self.sheep_in_goal)

        if np.all(self.sheep_in_goal == 1.0):
            reward += 250.0

        if self.steps >= self.max_steps and not np.all(self.sheep_in_goal == 1.0):
            missing_sheep = self.n_sheep - np.sum(self.sheep_in_goal)
            reward -= 70.0 * missing_sheep

        return float(reward)

    def _average_sheep_distance_to_goal(self):
        distances = []

        for i in range(self.n_sheep):
            if self.sheep_in_goal[i] == 1.0:
                distances.append(0.0)
            else:
                distance = np.linalg.norm(
                    self.sheep_pos[i].astype(np.float32) - self.goal_center
                )
                distances.append(distance)

        return float(np.mean(distances))

    def _flock_spread(self):
        if self.n_sheep <= 1:
            return 0.0

        center = np.mean(self.sheep_pos.astype(np.float32), axis=0)

        distances = [
            np.linalg.norm(sheep.astype(np.float32) - center)
            for sheep in self.sheep_pos
        ]

        return float(np.mean(distances))

    def _is_valid_position(self, pos):
        x, y = int(pos[0]), int(pos[1])

        if x < 0 or x >= self.grid_size:
            return False

        if y < 0 or y >= self.grid_size:
            return False

        if (x, y) in self.obstacle_cells:
            return False

        return True

    def _get_obs(self):
        obs = []

        obs.extend(self.dog_pos / (self.grid_size - 1))

        for sheep in self.sheep_pos:
            obs.extend(sheep / (self.grid_size - 1))

        obs.extend(self.goal_center / (self.grid_size - 1))
        obs.extend(self.sheep_in_goal)

        return np.array(obs, dtype=np.float32)

    def _get_info(self):
        return {
            "steps": self.steps,
            "sheep_in_goal": int(np.sum(self.sheep_in_goal)),
            "success_rate": float(np.mean(self.sheep_in_goal)),
            "flock_spread": self._flock_spread()
        }

    def render(self):
        if self.render_mode is None:
            return None

        cell_size = self.window_size // self.grid_size

        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            pygame.font.init()

            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )
            pygame.display.set_caption("SheepDogRL")

            self.font = pygame.font.SysFont("Arial", 18)

        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))

        for x in range(self.grid_size):
            for y in range(self.grid_size):
                rect = pygame.Rect(
                    x * cell_size,
                    y * cell_size,
                    cell_size,
                    cell_size
                )
                pygame.draw.rect(canvas, (220, 220, 220), rect, 1)

        for cell in self.goal_cells:
            x, y = cell
            rect = pygame.Rect(
                x * cell_size,
                y * cell_size,
                cell_size,
                cell_size
            )
            pygame.draw.rect(canvas, (120, 220, 120), rect)

        for cell in self.obstacle_cells:
            x, y = cell
            rect = pygame.Rect(
                x * cell_size,
                y * cell_size,
                cell_size,
                cell_size
            )
            pygame.draw.rect(canvas, (80, 80, 80), rect)

        for i, sheep in enumerate(self.sheep_pos):
            center = (
                int(sheep[0] * cell_size + cell_size / 2),
                int(sheep[1] * cell_size + cell_size / 2)
            )

            sheep_color = (230, 255, 230) if self.sheep_in_goal[i] == 1.0 else (245, 245, 245)

            pygame.draw.circle(canvas, sheep_color, center, cell_size // 3)
            pygame.draw.circle(canvas, (0, 0, 0), center, cell_size // 3, 2)

        dog_center = (
            int(self.dog_pos[0] * cell_size + cell_size / 2),
            int(self.dog_pos[1] * cell_size + cell_size / 2)
        )
        pygame.draw.circle(canvas, (50, 100, 240), dog_center, cell_size // 3)

        if self.font is not None:
            text = (
                f"Steps: {self.steps} | "
                f"Sheep: {int(np.sum(self.sheep_in_goal))}/{self.n_sheep} | "
                f"Spread: {self._flock_spread():.2f}"
            )
            text_surface = self.font.render(text, True, (0, 0, 0))
            canvas.blit(text_surface, (10, 10))

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])

        elif self.render_mode == "rgb_array":
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)),
                axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None
            self.clock = None
            self.font = None