from utils.logger import new_run, write_meta, log_vision, now
import os
import pyrealsense2 as rs
import numpy as np
import cv2

W, H, FPS = 640, 480, 30


def detect_red_object_center(color_bgr):
    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)

    # Red wraps HSV hue boundary -> two ranges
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
    if cv2.contourArea(c) < 800:  # tweak if needed
        return None, mask

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None, mask

    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])
    return (u, v), mask


def robust_depth_at_pixel(depth_frame, u, v, win=3):
    """
    Returns a robust depth estimate (meters) at pixel (u,v).
    If center depth is 0, samples a (2*win+1)^2 neighborhood and takes median of valid depths.
    """
    d = float(depth_frame.get_distance(u, v))
    if d > 0.0:
        return d

    ds = []
    for du in range(-win, win + 1):
        for dv in range(-win, win + 1):
            uu, vv = u + du, v + dv
            if 0 <= uu < W and 0 <= vv < H:
                val = float(depth_frame.get_distance(uu, vv))
                if val > 0.0:
                    ds.append(val)

    return float(np.median(ds)) if ds else 0.0


def main():
    # --- Logging setup ---
    paths = new_run(tag="vision")
    write_meta(
        paths.meta_path,
        {
            "stage": "vision",
            "streams": {"color": "rs", "depth": "rs_aligned_to_color"},
            "resolution": {"w": W, "h": H, "fps": FPS},
            "notes": "HSV red object detection + RealSense depth deprojection; logs per-frame detections.",
        },
    )
    frame_id = 0

    # --- RealSense setup ---
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color = np.asanyarray(color_frame.get_data())
            center, mask = detect_red_object_center(color)

            frame_id += 1

            if center is None:
                # Log "no detection"
                log_vision(
                    paths.vision_csv,
                    {
                        "t": now(),
                        "frame_id": frame_id,
                        "detected": False,
                        "u": "",
                        "v": "",
                        "depth_m": "",
                        "Xc": "",
                        "Yc": "",
                        "Zc": "",
                        "note": "no_contour",
                    },
                )

                # Optional: save periodic frames for debugging
                if frame_id % 60 == 0:
                    cv2.imwrite(os.path.join(paths.frames_dir, f"rgb_{frame_id:06d}.png"), color)
                    cv2.imwrite(os.path.join(paths.frames_dir, f"mask_{frame_id:06d}.png"), mask)

                cv2.imshow("RGB + Apple Center", color)
                cv2.imshow("Mask", mask)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            # --- Detection exists ---
            u, v = center

            # Robust depth (meters)
            d = robust_depth_at_pixel(depth_frame, u, v, win=3)

            if d <= 0.0:
                # Log detected but depth invalid
                log_vision(
                    paths.vision_csv,
                    {
                        "t": now(),
                        "frame_id": frame_id,
                        "detected": True,
                        "u": u,
                        "v": v,
                        "depth_m": "",
                        "Xc": "",
                        "Yc": "",
                        "Zc": "",
                        "note": "depth_invalid",
                    },
                )
            else:
                # Deproject (camera frame, meters)
                intr = color_frame.profile.as_video_stream_profile().intrinsics
                Xc, Yc, Zc = rs.rs2_deproject_pixel_to_point(intr, [u, v], d)

                # Log detection + 3D
                log_vision(
                    paths.vision_csv,
                    {
                        "t": now(),
                        "frame_id": frame_id,
                        "detected": True,
                        "u": u,
                        "v": v,
                        "depth_m": float(d),
                        "Xc": float(Xc),
                        "Yc": float(Yc),
                        "Zc": float(Zc),
                        "note": "",
                    },
                )

                # Overlay
                cv2.circle(color, (u, v), 8, (0, 255, 0), -1)
                cv2.putText(
                    color,
                    f"u,v=({u},{v})  Z={Zc:.3f}m",
                    (u + 10, max(20, v - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    color,
                    f"CamXYZ=({Xc:.3f},{Yc:.3f},{Zc:.3f}) m",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            # Optional: save periodic frames for debugging
            if frame_id % 60 == 0:
                cv2.imwrite(os.path.join(paths.frames_dir, f"rgb_{frame_id:06d}.png"), color)
                cv2.imwrite(os.path.join(paths.frames_dir, f"mask_{frame_id:06d}.png"), mask)

            cv2.imshow("RGB + Apple Center", color)
            cv2.imshow("Mask", mask)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
