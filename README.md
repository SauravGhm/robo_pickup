# xArm Apple Pickup (ROS-free)

## 1. Test aligned RealSense streams
python vision/realsense_aligned.py

## 2. Detect apple + get 3D coordinates
python vision/apple_3d.py

## 3. Calibrate camera to xArm base
python calibration/calibrate_cam_to_arm.py

## 4. Pick apple with xArm
python robot/pick_apple_xarm.py
