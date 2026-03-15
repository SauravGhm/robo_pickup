import pyrealsense2 as rs
import numpy as np
import cv2
from xarm.wrapper import XArmAPI

# -----------------------------
# IMPORTANT: Put your transform here
# This is a placeholder identity (WRONG). Replace after calibration.
T_base_cam = np.eye(4)
# -----------------------------

def detect_red_center(color_bgr):
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 120, 70]); upper1 = np.array([10, 255, 255])
    lower2 = np.array([170, 120, 70]); upper2 = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
    mask = cv2.medianBlur(mask, 7)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 800:
        return None, mask
    M = cv2.moments(c)
    if M["m00"] == 0:
        return None, mask
    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])
    return (u, v), mask

def cam_to_base(p_cam_m):
    p = np.array([p_cam_m[0], p_cam_m[1], p_cam_m[2], 1.0])
    pb = T_base_cam @ p
    return pb[:3]

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def main():
    ARM_IP = "192.168.1.205"  # change to your xArm IP
    arm = XArmAPI(ARM_IP)
    arm.motion_enable(True)
    arm.set_mode(0)
    arm.set_state(0)

    # --- RealSense ---
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    # Safety parameters (meters)
    Z_MIN = 0.05      # never go below this in base frame (adjust!)
    APPROACH_DZ = 0.10  # approach height above target

    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color = np.asanyarray(color_frame.get_data())
            center, mask = detect_red_center(color)

            if center:
                u, v = center
                d = depth_frame.get_distance(u, v)
                if d == 0:
                    continue

                intr = color_frame.profile.as_video_stream_profile().intrinsics
                Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [u, v], d)  # meters

                # Convert cam->base (meters)
                xb, yb, zb = cam_to_base([Xc, Yc, Zc])

                # Clamp for safety
                zb = clamp(zb, Z_MIN, 2.0)
                z_approach = clamp(zb + APPROACH_DZ, Z_MIN + 0.05, 2.0)

                # Overlay
                cv2.circle(color, (u, v), 8, (0,255,0), -1)
                cv2.putText(color, f"Base(m)=({xb:.3f},{yb:.3f},{zb:.3f})",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.putText(color, "Press P to pick (SAFE TEST)", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                cv2.imshow("RGB", color)
                cv2.imshow("Mask", mask)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

                # Only move when you explicitly press 'p'
                if key == ord('p'):
                    # Convert meters -> mm for xArm
                    Xmm, Ymm, Zmm = xb*1000.0, yb*1000.0, z_approach*1000.0
                    Zpick_mm = zb*1000.0

                    # Very conservative, straight-down pick (you will refine later)
                    arm.open_lite6_gripper() if hasattr(arm, "open_lite6_gripper") else arm.open_gripper()

                    # Approach above
                    arm.set_position(Xmm, Ymm, Zmm, 180, 0, 0, wait=True)

                    # Descend
                    arm.set_position(Xmm, Ymm, Zpick_mm, 180, 0, 0, wait=True)

                    # Close
                    arm.close_lite6_gripper() if hasattr(arm, "close_lite6_gripper") else arm.close_gripper()

                    # Lift
                    arm.set_position(Xmm, Ymm, Zmm, 180, 0, 0, wait=True)

            else:
                cv2.imshow("RGB", color)
                cv2.imshow("Mask", mask)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        arm.disconnect()

if __name__ == "__main__":
    main()
