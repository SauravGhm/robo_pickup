import os, time
from xarm.wrapper import XArmAPI

ip = os.environ["ARM_IP"]
arm = XArmAPI(ip)
arm.connect()

print("motion_enable:", arm.motion_enable(True))
print("clean_error:", arm.clean_error())
print("clean_warn:", arm.clean_warn())

print("set_mode(0):", arm.set_mode(0))      # position mode
time.sleep(0.2)

print("set_state(0):", arm.set_state(0))    # ready
time.sleep(0.5)

print("get_state:", arm.get_state())
print("err/warn:", arm.get_err_warn_code())

# Bigger jog so you can SEE it (mm)
ret = arm.set_position(
    x=-100, y=0, z=0,
    is_relative=True,
    speed=50,
    wait=True
)
print("set_position ret:", ret)
print("get_state after:", arm.get_state(), "err/warn:", arm.get_err_warn_code())

arm.disconnect()
