# robot/pose_library.py
# A small set of SAFE-ish joint poses (degrees) to start.
# You MUST adjust these to your xArm model/workspace to avoid collisions.

POSES_DEG = [
    # name, [j1..j7] degrees
    ("p0_homeish",  [0,  -30,  0,  60,  0,  90,  0]),
    ("p1_left",     [-20, -35,  5,  65,  0,  95,  0]),
    ("p2_right",    [ 20, -35, -5,  65,  0,  95,  0]),
    ("p3_forward",  [  0, -20,  0,  55,  0,  90,  0]),
    ("p4_back",     [  0, -45,  0,  70,  0,  95,  0]),
]
