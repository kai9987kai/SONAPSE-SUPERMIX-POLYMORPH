"""Optional Gymnasium wrapper for the versioned local feature interface."""
import gymnasium as gym
import numpy as np

from .polyworld import ACTIONS, FEATURES, Spec, World


class PolyWorldEnv(gym.Env):
    def __init__(self, spec=Spec()):
        self.world_spec = spec
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(-1, 1, (FEATURES,), dtype=np.float32)
        self.world = None

    def _observe(self):
        return np.asarray(self.world.observe(), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        world_seed = seed if seed is not None else int(self.np_random.integers(2**32))
        self.world = World(self.world_spec, world_seed)
        return self._observe(), {"seed": world_seed}

    def step(self, action):
        reward, terminated, truncated = self.world.step(action)
        return self._observe(), reward, terminated, truncated, {"success": self.world.success}

