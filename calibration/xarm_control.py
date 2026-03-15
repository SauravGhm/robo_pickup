from xarm.wrapper import XArmAPI

def move_to_pickup(arm_ip, x, y, z):
    arm = XArmAPI(arm_ip)
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)
    arm.set_position(x, y, z, 180, 0, 0, wait=True)
    arm.open_gripper()
    

