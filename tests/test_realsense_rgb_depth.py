import pyrealsense2 as rs
import numpy as np
import cv2

# Use OpenCV to open the v4l2 device for RGB (e.g. /dev/video6)
cap = cv2.VideoCapture("/dev/video6", cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

pipeline = rs.pipeline()
config = rs.config()

# Only enable depth on the RealSense pipeline to avoid grabbing the laptop camera
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

pipeline.start(config)

try:
    while True:
        # Read color from v4l2 device
        ret, color = cap.read()
        if not ret:
            # skip or retry if color not ready
            continue

        # Read depth from RealSense
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            continue

        depth = np.asanyarray(depth_frame.get_data())

        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth, alpha=0.03),
            cv2.COLORMAP_JET
        )

        cv2.imshow("RGB (v4l2 /dev/video6)", color)
        cv2.imshow("Depth (RealSense)", depth_colormap)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    cap.release()
    pipeline.stop()
    cv2.destroyAllWindows()
