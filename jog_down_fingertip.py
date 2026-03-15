import os
import time
from xarm.wrapper import XArmAPI

STEP_MM = 2.0      # jog step (mm) – change to 1.0 if you want ultra slow
SPEED   = 5000
ACC     = 5000

def main():
    arm = XArmAPI(os.environ["ARM_IP"])
    arm.connect()

    # Clean & ready
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)
    time.sleep(0.5)

    print("\nJogging DOWN in small steps.")
    print("➡️  Place a sheet of paper on the table.")
    print("➡️  Press ENTER to jog down by", STEP_MM, "mm.")
    print("➡️  STOP when the paper is just trapped under the fingertips.\n")

    while True:
        input("Press ENTER to jog down (Ctrl+C to stop)...")

        code, pose = arm.get_position(is_radian=False)
        if code != 0:
            print("Failed to get pose")
            break

        x, y, z, r, p, w = pose
        new_z = z - STEP_MM

        ret = arm.set_position(
            x=x, y=y, z=new_z,
            roll=r, pitch=p, yaw=w,
            speed=SPEED, mvacc=ACC,
            wait=True
        )

        print(f"Moved to Z = {new_z:.2f} mm | ret={ret}")

    arm.disconnect()

if __name__ == "__main__":
    main()
