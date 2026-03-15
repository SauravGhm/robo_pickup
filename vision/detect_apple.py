import cv2
import numpy as np

def detect_red_object_center(bgr):
    import cv2, numpy as np

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Red HSV ranges (from hsb_tuning)
    lower1 = np.array([0, 60, 42])
    upper1 = np.array([12, 255, 255])

    lower2 = np.array([168, 60, 42])
    upper2 = np.array([179, 255, 255])

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    mask = cv2.erode(mask, None, iterations=1)
    mask = cv2.dilate(mask, None, iterations=3)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask

    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 200:
        return None, mask

    M = cv2.moments(c)
    if M["m00"] == 0:
        return None, mask

    u = int(M["m10"] / M["m00"])
    v = int(M["m01"] / M["m00"])

    return (u, v), mask

