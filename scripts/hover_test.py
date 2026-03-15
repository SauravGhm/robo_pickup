import os
import time
from xarm.wrapper import XArmAPI

ARM_IP = os.environ["ARM_IP"]

# Ball base position (from vision.ball_pose_once)
Xb = 0.301
Yb = -0.113
Zb = 0.420

HOVER_OFFSET = 0.10  # 10 cm safety margin

arm = XArmAPI(ARM_IP)
arm.connect()

# Required reset sequence
arm.clean_error()
arm.clean_warn()
arm.motion_enable(True)
arm.set_mode(0)    # position mode
arm.set_state(0)   # ready
time.sleep(1.0)

print("Moving to hover...")

ret = arm.set_position(
    x=Xb * 1000,
    y=Yb * 1000,
    z=(Zb + HOVER_OFFSET) * 1000,
    roll=180, pitch=0, yaw=0,   # adjust later if needed
    speed=30,
    wait=True
)

print("Move return:", ret)
print("State:", arm.get_state())
print("Err/Warn:", arm.get_err_warn_code())

arm.disconnect()
