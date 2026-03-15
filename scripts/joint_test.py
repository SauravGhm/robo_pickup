import os, time
from xarm.wrapper import XArmAPI

arm = XArmAPI(os.environ["ARM_IP"])
arm.connect()

arm.motion_enable(True)
arm.clean_error()
arm.clean_warn()

arm.set_mode(0)   # position
arm.set_state(0)  # ready
time.sleep(0.5)

code, joints = arm.get_servo_angle(is_radian=False)
print("Current joints:", joints)

# Move joint 1 by +2 degrees
joints[0] += 2.0

ret = arm.set_servo_angle(
    angle=joints,
    is_radian=False,
    speed=10,
    mvacc=50,
    wait=True
)

print("ret:", ret)
arm.disconnect()
