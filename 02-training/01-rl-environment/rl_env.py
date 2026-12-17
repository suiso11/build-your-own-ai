"""Minimal RL environment API: bandit, grid world, and rollout collection."""

import random

_ACTIONS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class Env:
    """Base environment: reset() -> obs, step(action) -> (obs, reward, done, info)."""

    def reset(self):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError


class BanditEnv(Env):
    """One action per arm with seeded Gaussian reward noise."""

    def __init__(self, means, noise=0.1, seed=0):
        if not means:
            raise ValueError("means must be non-empty")
        self.means = [float(m) for m in means]
        self.noise = float(noise)
        self.seed = seed
        self.rng = random.Random(seed)

    def reset(self):
        self.rng = random.Random(self.seed)
        return 0

    def step(self, action):
        if not 0 <= action < len(self.means):
            raise ValueError(f"invalid action {action}")
        reward = self.means[action]
        if self.noise:
            reward += self.rng.gauss(0.0, self.noise)
        return 0, reward, False, {}


class GridWorldEnv(Env):
    """Grid with 'S' start, 'G' goal, '#' walls; actions 0=up, 1=right, 2=down, 3=left."""

    def __init__(self, grid, max_steps=50, step_cost=-0.01, goal_reward=1.0):
        self.grid = [list(row) for row in grid]
        self.max_steps = max_steps
        self.step_cost = float(step_cost)
        self.goal_reward = float(goal_reward)
        self.start = self.goal = None
        for r, row in enumerate(self.grid):
            for c, cell in enumerate(row):
                if cell == "S":
                    self.start = (r, c)
                elif cell == "G":
                    self.goal = (r, c)
        if self.start is None or self.goal is None:
            raise ValueError("grid needs both 'S' and 'G'")
        self.pos = self.start
        self.steps = 0

    def reset(self):
        self.pos = self.start
        self.steps = 0
        return self.pos

    def step(self, action):
        if not 0 <= action < len(_ACTIONS):
            raise ValueError(f"invalid action {action}")
        self.steps += 1
        dr, dc = _ACTIONS[action]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if (
            0 <= nr < len(self.grid)
            and 0 <= nc < len(self.grid[0])
            and self.grid[nr][nc] != "#"
        ):
            self.pos = (nr, nc)
        terminated = self.pos == self.goal
        truncated = self.steps >= self.max_steps
        reward = self.goal_reward if terminated else self.step_cost
        return self.pos, reward, terminated or truncated, {
            "terminated": terminated,
            "truncated": truncated,
        }


def rollout(env, policy, episodes, max_steps=100):
    """Run a policy for episodes, returning per-episode trajectory and total return."""
    results = []
    for _ in range(episodes):
        obs = env.reset()
        trajectory = []
        total = 0.0
        for _ in range(max_steps):
            action = policy(obs)
            next_obs, reward, done, info = env.step(action)
            trajectory.append(
                {
                    "obs": obs,
                    "action": action,
                    "reward": reward,
                    "next_obs": next_obs,
                    "done": done,
                    "info": info,
                }
            )
            total += reward
            obs = next_obs
            if done:
                break
        results.append({"trajectory": trajectory, "return": total})
    return results
