import os
import time
from xarm.wrapper import XArmAPI

ARM_IP = os.environ.get("ARM_IP", "").strip()
if not ARM_IP:
    raise RuntimeError("export ARM_IP=192.168.1.229")

OPEN_POS = 850   # typical open range (0-850/1000 varies by setup)
CLOSE_POS = 0    # closed

def gripper_init(arm):
    # Works for most xArm + G2 setups
    if hasattr(arm, "set_gripper_enable"):
        arm.set_gripper_enable(True)
        time.sleep(0.2)
    if hasattr(arm, "set_gripper_mode"):
        arm.set_gripper_mode(0)  # 0: position mode
        time.sleep(0.2)
    if hasattr(arm, "set_gripper_speed"):
        arm.set_gripper_speed(2000)  # safe medium-fast
        time.sleep(0.2)

def gripper_open(arm):
    if hasattr(arm, "set_gripper_position"):
        return arm.set_gripper_position(OPEN_POS, wait=True)
    if hasattr(arm, "open_gripper"):
        return arm.open_gripper(wait=True)
    raise RuntimeError("No supported gripper open API found")

def gripper_close(arm):
    if hasattr(arm, "set_gripper_position"):
        return arm.set_gripper_position(CLOSE_POS, wait=True)
    if hasattr(arm, "close_gripper"):
        return arm.close_gripper(wait=True)
    raise RuntimeError("No supported gripper close API found")

def main():
    arm = XArmAPI(ARM_IP)
    arm.connect()

    # basic ready
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)
    time.sleep(0.3)

    gripper_init(arm)

    print("Opening...")
    print("ret:", gripper_open(arm))
    time.sleep(1.0)

    print("Closing...")
    print("ret:", gripper_close(arm))
    time.sleep(1.0)

    print("Opening again...")
    print("ret:", gripper_open(arm))

    arm.disconnect()

if __name__ == "__main__":
    main()
