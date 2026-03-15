#!/usr/bin/env python3
import os
import pybullet as p
import pybullet_data


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    urdf = os.path.join(script_dir, "..", "data", "models", "xarm7.urdf")
    urdf = os.path.abspath(urdf)

    cid = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    robot = p.loadURDF(urdf, useFixedBase=True)

    for i in range(p.getNumJoints(robot)):
        info = p.getJointInfo(robot, i)
        print(i, info[12].decode())

    p.disconnect(cid)


if __name__ == "__main__":
    main()