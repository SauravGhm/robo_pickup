import os, time
from xarm.wrapper import XArmAPI

arm = XArmAPI(os.environ["ARM_IP"])
arm.connect()

print("clean_error:", arm.clean_error())
print("clean_warn:", arm.clean_warn())

print("motion_enable:", arm.motion_enable(True))
time.sleep(0.2)

print("set_mode(0):", arm.set_mode(0))
time.sleep(0.2)

# STOP -> READY sequence
print("set_state(4) STOP:", arm.set_state(4))
time.sleep(1.0)
print("set_state(0) READY:", arm.set_state(0))
time.sleep(1.0)

print("STATE:", arm.get_state())
print("ERR/WARN:", arm.get_err_warn_code())

arm.disconnect()
