#!/usr/bin/env python3
import numpy as np
from xarm.wrapper import XArmAPI

ARM_IP = "192.168.1.229"

T_BASE_CAM_PATH = "data/calibration/T_base_cam.npy"
T_TCP_CAM_PATH = "data/calibration/T_tcp_cam.npy"


def rpy_deg_to_R(roll, pitch, yaw):
    r = np.deg2rad(roll)
    p = np.deg2rad(pitch)
    y = np.deg2rad(yaw)

    Rx = np.array([[1,0,0],
                   [0,np.cos(r),-np.sin(r)],
                   [0,np.sin(r),np.cos(r)]])

    Ry = np.array([[np.cos(p),0,np.sin(p)],
                   [0,1,0],
                   [-np.sin(p),0,np.cos(p)]])

    Rz = np.array([[np.cos(y),-np.sin(y),0],
                   [np.sin(y),np.cos(y),0],
                   [0,0,1]])

    return Rz @ Ry @ Rx


def T_from_pose(x,y,z,r,p,w):
    T = np.eye(4)
    T[:3,:3] = rpy_deg_to_R(r,p,w)
    T[:3,3] = np.array([x,y,z]) / 1000.0
    return T


print("\nConnecting to robot...")
arm = XArmAPI(ARM_IP)
arm.connect()

code, pose = arm.get_position(is_radian=False)

if code != 0:
    raise RuntimeError("Could not read robot pose")

x,y,z,r,p,w = pose
print("\nRobot TCP pose (mm,deg):")
print(pose)

T_base_tcp = T_from_pose(x,y,z,r,p,w)

print("\nLoading calibration...")

T_base_cam = None
T_tcp_cam = None

try:
    T_base_cam = np.load(T_BASE_CAM_PATH)
    print("Loaded T_base_cam")
except:
    print("No T_base_cam found")

try:
    T_tcp_cam = np.load(T_TCP_CAM_PATH)
    print("Loaded T_tcp_cam")
except:
    print("No T_tcp_cam found")

# compute camera position
if T_tcp_cam is not None:

    T_base_cam_calc = T_base_tcp @ T_tcp_cam
    cam_pos = T_base_cam_calc[:3,3]

elif T_base_cam is not None:

    cam_pos = T_base_cam[:3,3]

else:
    raise RuntimeError("No calibration file found")

tcp_pos = T_base_tcp[:3,3]

offset = cam_pos - tcp_pos

print("\nCamera position in base frame (mm):")
print(cam_pos * 1000)

print("\nTCP position in base frame (mm):")
print(tcp_pos * 1000)

print("\nCamera -> TCP offset (mm):")
print(offset * 1000)

print("\nCamera -> TCP offset (inches):")
print(offset * 39.3701)

arm.disconnect()