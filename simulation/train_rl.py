import os

try:
    from stable_baselines3 import PPO
except Exception as e:
    raise RuntimeError("stable-baselines3 not installed. pip install stable-baselines3 gymnasium pybullet") from e

from rl_env import make_env


def main():
    env = make_env(render=False)
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=10000)
    os.makedirs("data/rl", exist_ok=True)
    model.save("data/rl/ppo_pick_place")


if __name__ == "__main__":
    main()
