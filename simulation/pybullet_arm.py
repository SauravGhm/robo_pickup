import pybullet as p, pybullet_data, time

def run_sim():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")
    robot = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)
    apple = p.loadURDF("sphere_small.urdf", [0.5, 0, 0.05])
    while True:
        p.stepSimulation()
        time.sleep(1./240.)

