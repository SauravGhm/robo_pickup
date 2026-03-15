import os

from pybullet_env import XArmPickPlacePyBulletEnv, SimConfig


def make_env(render=False):
    urdf = os.environ.get("XARM_URDF_PATH", "").strip()
    ee_link = os.environ.get("XARM_EE_LINK", "").strip()
    if not urdf:
        raise RuntimeError("Set XARM_URDF_PATH to your xArm URDF path")
    if not ee_link:
        raise RuntimeError("Set XARM_EE_LINK to your end-effector link index")
    cfg = SimConfig(urdf_path=urdf, ee_link_index=int(ee_link), render=render)
    return XArmPickPlacePyBulletEnv(cfg)
