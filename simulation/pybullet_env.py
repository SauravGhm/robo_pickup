import os
import time
from dataclasses import dataclass

import numpy as np
import pybullet as p
import pybullet_data

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym
    from gym import spaces


@dataclass
class SimConfig:
    urdf_path: str
    ee_link_index: int
    time_step: float = 1.0 / 240.0
    render: bool = False


class XArmPickPlacePyBulletEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, config: SimConfig):
        super().__init__()
        self.cfg = config
        self._cid = None
        self.robot_id = None
        self.ball_id = None
        self.box_id = None

        # Actions: delta xyz + gripper
        self.action_space = spaces.Box(low=np.array([-1,-1,-1,-1]), high=np.array([1,1,1,1]), dtype=np.float32)
        # Observations: ee xyz + ball xyz + box xyz
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self._cid is None:
            self._cid = p.connect(p.GUI if self.cfg.render else p.DIRECT)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.cfg.time_step)

        p.loadURDF("plane.urdf")
        self.robot_id = p.loadURDF(self.cfg.urdf_path, useFixedBase=True)

        # ball + box placeholders
        self.ball_id = p.loadURDF("sphere_small.urdf", [0.4, 0.0, 0.02])
        self.box_id = p.loadURDF("cube_small.urdf", [0.6, -0.2, 0.02])

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        # TODO: implement IK to move ee; placeholder reward
        for _ in range(10):
            p.stepSimulation()
        obs = self._get_obs()
        reward = self._reward(obs)
        terminated = False
        truncated = False
        info = {}
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        ee = p.getLinkState(self.robot_id, self.cfg.ee_link_index)[0]
        ball = p.getBasePositionAndOrientation(self.ball_id)[0]
        box = p.getBasePositionAndOrientation(self.box_id)[0]
        return np.array([*ee, *ball, *box], dtype=np.float32)

    def _reward(self, obs):
        ee = obs[0:3]
        ball = obs[3:6]
        box = obs[6:9]
        d_ee_ball = np.linalg.norm(ee - ball)
        d_ball_box = np.linalg.norm(ball - box)
        return -d_ee_ball - 0.5 * d_ball_box

    def render(self):
        return None

    def close(self):
        if self._cid is not None:
            p.disconnect(self._cid)
            self._cid = None
