import cv2
import numpy as np

_HSV_GREEN  = ([40,  60,  60], [80,  255, 255])
_HSV_YELLOW = ([20, 100, 100], [35,  255, 255])
_HSV_RED_LO = ([0,  120,  70], [10,  255, 255])
_HSV_RED_HI = ([170, 120, 70], [180, 255, 255])

MIN_TOKEN_AREA = 500
MAX_TOKEN_AREA = 20000

_brightness_history = []

def _largest_contour_center(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    valid = [c for c in contours if MIN_TOKEN_AREA < cv2.contourArea(c) < MAX_TOKEN_AREA]
    if not valid:
        return None
    largest = max(valid, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M['m00'] == 0:
        return None
    return (int(M['m10'] / M['m00']), int(M['m01'] / M['m00']), cv2.contourArea(largest))

def detect_tokens(frame):
    h = frame.shape[0]
    frame = frame[:int(h * 0.65), :]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green_mask  = cv2.inRange(hsv, np.array(_HSV_GREEN[0]),  np.array(_HSV_GREEN[1]))
    yellow_mask = cv2.inRange(hsv, np.array(_HSV_YELLOW[0]), np.array(_HSV_YELLOW[1]))
    red_mask    = (cv2.inRange(hsv, np.array(_HSV_RED_LO[0]), np.array(_HSV_RED_LO[1])) |
                   cv2.inRange(hsv, np.array(_HSV_RED_HI[0]), np.array(_HSV_RED_HI[1])))
    return {
        'green':  _largest_contour_center(green_mask),
        'red':    _largest_contour_center(red_mask),
        'yellow': _largest_contour_center(yellow_mask),
    }

def detect_lane_deviation(frame):
    h, w    = frame.shape[:2]
    roi     = frame[int(h * 0.55):h, :]
    gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 50, 150)
    lines   = cv2.HoughLinesP(edges, 1, np.pi / 180,
                               threshold=30, minLineLength=30, maxLineGap=80)
    if lines is None:
        return None
    mid_x             = w // 2
    left_xs, right_xs = [], []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        if abs((y2 - y1) / (x2 - x1)) < 0.3:
            continue
        cx = (x1 + x2) // 2
        (left_xs if cx < mid_x else right_xs).append(cx)
    if not left_xs and not right_xs:
        return None
    left_x  = float(np.mean(left_xs))  if left_xs  else 0.0
    right_x = float(np.mean(right_xs)) if right_xs else float(w)
    return float(np.clip((((left_x + right_x) / 2) - mid_x) / mid_x, -1.0, 1.0))

def detect_darkness(frame):
    """Challenge 1: detects a relative brightness drop — works on dark night backgrounds."""
    global _brightness_history
    if frame is None:
        return False
    current = float(frame.mean())
    _brightness_history.append(current)
    if len(_brightness_history) > 300:
        _brightness_history.pop(0)
    if len(_brightness_history) < 50:
        return False
    return current < max(_brightness_history) * 0.60

def detect_rear_threat(back_frame):
    """Challenge 2 & 3: detects a car behind using shape (boxy car vs round token)."""
    if back_frame is None:
        return False
    h, w = back_frame.shape[:2]
    roi  = back_frame[int(h * 0.25):int(h * 0.68), int(w * 0.20):int(w * 0.80)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 800:
            continue
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        if (4 * np.pi * area / (perimeter ** 2)) < 0.60:
            return True
    return False
