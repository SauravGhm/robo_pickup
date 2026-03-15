from utils.logger import new_run, write_meta, log_calib, now
import os
import time
import numpy as np
import cv2
import pyrealsense2 as rs

W, H, FPS = 640, 480, 30

DATA_DIR = os.path.join("data", "calibration")
CAM_NPY = os.path.join(DATA_DIR, "cam_points.npy")
ARM_NPY = os.path.join(DATA_DIR, "arm_points.npy")

# --------- Red ball detector (HSV) ----------
def detect_red_center(color_bgr):
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)

    lower1 = np.array([0, 120, 70], dtype=np.uint8)
    upper1 = np.array([10, 255, 255], dtype=np.uint8)
    lower2 = np.array([170, 120, 70], dtype=np.uint8)
    upper2 = np.array([180, 255, 255], dtype=np.uint8)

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


def robust_depth(depth_frame, u, v, win=3):
    d = float(depth_frame.get_distance(u, v))
    if d > 0.0:
        return d

    vals = []
    for du in range(-win, win + 1):
        for dv in range(-win, win + 1):
            uu, vv = u + du, v + dv
            if 0 <= uu < W and 0 <= vv < H:
                dd = float(depth_frame.get_distance(uu, vv))
                if dd > 0.0:
                    vals.append(dd)
    return float(np.median(vals)) if vals else 0.0


# --------- xArm position reader (NO motion) ----------
def make_arm():
    """
    Tries to connect to xArm. You must set ARM_IP env var:
      export ARM_IP=192.168.x.x
    This function NEVER commands motion.
    """
    arm_ip = os.environ.get("ARM_IP", "").strip()
    if not arm_ip:
        raise RuntimeError("ARM_IP env var not set. Example: export ARM_IP=192.168.1.222")

    # Try official xArm Python SDK
    try:
        from xarm.wrapper import XArmAPI
        arm = XArmAPI(arm_ip)
        # Do not enable motors / do not set mode/state here.
        return ("xarm_sdk", arm)
    except Exception as e:
        raise RuntimeError(f"Failed to import/connect xArm SDK via xarm.wrapper. Error: {e}")


def read_arm_tcp_meters(arm_tuple):
    """
    Returns TCP position in meters in base frame: (Xb, Yb, Zb)
    xArm API get_position() returns mm and angles depending on call.
    """
    kind, arm = arm_tuple

    if kind == "xarm_sdk":
        # xArm get_position returns (code, [x,y,z,roll,pitch,yaw]) typically in mm/deg
        code, pose = arm.get_position(is_radian=False)
        if code != 0 or pose is None or len(pose) < 3:
            raise RuntimeError(f"xArm get_position failed. code={code}, pose={pose}")
        x_mm, y_mm, z_mm = float(pose[0]), float(pose[1]), float(pose[2])
        return (x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0)

    raise RuntimeError("Unknown arm backend")


def load_existing_points():
    cam_pts, arm_pts = [], []

    def safe_load(path):
        if not os.path.exists(path):
            return None
        # If file is empty, treat as missing
        if os.path.getsize(path) == 0:
            return None
        try:
            return np.load(path).tolist()
        except Exception:
            return None

    cam = safe_load(CAM_NPY)
    arm = safe_load(ARM_NPY)

    if cam is None and arm is None:
        return [], []

    # If one is missing/corrupt, force reset (safer than mismatched arrays)
    if cam is None or arm is None:
        print("WARNING: Existing calibration files are missing/corrupt. Resetting saved points.")
        return [], []

    if len(cam) != len(arm):
        print("WARNING: cam_points and arm_points length mismatch. Resetting saved points.")
        return [], []

    return cam, arm



def save_points(cam_pts, arm_pts):
    os.makedirs(DATA_DIR, exist_ok=True)
    np.save(CAM_NPY, np.asarray(cam_pts, dtype=np.float64))
    np.save(ARM_NPY, np.asarray(arm_pts, dtype=np.float64))


def main():
    print("\n=== COLLECT CALIBRATION PAIRS ===")
    print("Keys: [c]=capture pair  [q]=quit  [r]=reset/delete saved points\n")
    print("SAFETY: This script does NOT move the arm. You must manually jog the arm above the ball.\n")

    # logging run
    paths = new_run(tag="calibration")
    write_meta(paths.meta_path, {
        "stage": "calibration_collect",
        "resolution": {"w": W, "h": H, "fps": FPS},
        "notes": "Capture (camera 3D, arm TCP) pairs. Press 'c' to record."
    })

    # connect arm
    arm = make_arm()
    print("Connected to xArm (read-only).")

    # load existing points if present
    cam_pts, arm_pts = load_existing_points()
    pair_id = len(cam_pts)
    if pair_id > 0:
        print(f"Loaded existing pairs: {pair_id} (from {DATA_DIR})")

    # RealSense setup
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    pipeline.start(config)
    align = rs.align(rs.stream.color)

    last_center = None
    last_cam_xyz = None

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

            note = ""
            if center is not None:
                u, v = center
                d = robust_depth(depth_frame, u, v, win=3)
                if d > 0.0:
                    intr = color_frame.profile.as_video_stream_profile().intrinsics
                    Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [u, v], d)
                    last_center = (u, v)
                    last_cam_xyz = (float(Xc), float(Yc), float(Zc))
                    # overlay
                    cv2.circle(color, (u, v), 8, (0, 255, 0), -1)
                    cv2.putText(color, f"u,v=({u},{v})  Z={Zc:.3f}m",
                                (u + 10, max(20, v - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(color, f"CamXYZ=({Xc:.3f},{Yc:.3f},{Zc:.3f}) m",
                                (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                else:
                    note = "depth_invalid"
            else:
                note = "no_detection"

            cv2.imshow("RGB + Ball Center", color)
            cv2.imshow("Mask", mask)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            if key == ord('r'):
                # reset saved points (dangerous but sometimes needed)
                cam_pts, arm_pts = [], []
                save_points(cam_pts, arm_pts)
                pair_id = 0
                print("RESET: Deleted saved point arrays (cam_points.npy / arm_points.npy).")
                continue

            if key == ord('c'):
                if last_cam_xyz is None:
                    print("Cannot capture: no valid camera 3D yet (need detection + valid depth).")
                    continue

                # read arm TCP (meters)
                try:
                    Xb, Yb, Zb = read_arm_tcp_meters(arm)
                except Exception as e:
                    print(f"Cannot capture: failed reading arm TCP: {e}")
                    continue

                Xc, Yc, Zc = last_cam_xyz

                cam_pts.append([Xc, Yc, Zc])
                arm_pts.append([Xb, Yb, Zb])
                save_points(cam_pts, arm_pts)

                # log
                log_calib(paths.calib_csv, {
                    "t": now(),
                    "pair_id": pair_id,
                    "Xc": Xc, "Yc": Yc, "Zc": Zc,
                    "Xb": Xb, "Yb": Yb, "Zb": Zb,
                    "note": ""
                })

                print(f"[CAPTURED #{pair_id}] Cam=({Xc:.3f},{Yc:.3f},{Zc:.3f}) m  "
                      f"ArmBaseTCP=({Xb:.3f},{Yb:.3f},{Zb:.3f}) m")

                pair_id += 1

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

        # optional: disconnect arm SDK cleanly
        try:
            kind, a = arm
            if kind == "xarm_sdk":
                a.disconnect()
        except Exception:
            pass

    print("\nDone collecting points.")
    print(f"Saved: {CAM_NPY} and {ARM_NPY}")
    print("Next: run python3 -m calibration.calibrate_cam_to_arm\n")


if __name__ == "__main__":
    main()
