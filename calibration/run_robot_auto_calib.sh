#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

rm -f data/calibration/cam_points.npy data/calibration/arm_points.npy data/calibration/T_base_cam.npy || true

echo "[1/2] Robot auto-pose + auto-capture"
python3 -m calibration.robot_auto_collect_points

echo "[2/2] Solve calibration + RMSE"
python3 -m calibration.calibrate_cam_to_arm
