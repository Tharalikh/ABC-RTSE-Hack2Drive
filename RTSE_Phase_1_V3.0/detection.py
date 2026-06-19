import cv2
import numpy as np

# ---------------------------------------------------------------------------
# HSV ranges tuned to the ACTUAL SpeedTrials2D token colors.
# Measured from real game frames:
#   green tokens  : H~60, S~70-99, V~227  (glossy -> low S floor needed)
#   "red" tokens  : actually PALE PINK, H~0-1, S~103-114, V~251 (low S floor!)
#   yellow tokens : H~18, S~215, V~226
# ---------------------------------------------------------------------------
_HSV_GREEN  = ([40,  45, 110], [85,  255, 255])
_HSV_YELLOW = ([15, 120, 120], [34,  255, 255])
_HSV_RED_LO = ([0,   70, 140], [11,  255, 255])   # pink wraps near H=0
_HSV_RED_HI = ([165, 70, 140], [180, 255, 255])

# Area thresholds as a FRACTION of the ROI area -> resolution independent.
# (A fixed pixel threshold breaks when the camera resolution or token distance
#  changes; fractions scale automatically.)
_MIN_AREA_FRAC = 0.0008
_MAX_AREA_FRAC = 0.30

_brightness_history = []


def _largest_contour_center(mask, frame_area):
    """Return (cx, cy, area) of the largest valid contour, or None."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    lo = frame_area * _MIN_AREA_FRAC
    hi = frame_area * _MAX_AREA_FRAC
    valid = [c for c in cnts if lo < cv2.contourArea(c) < hi]
    if not valid:
        return None
    largest = max(valid, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M['m00'] == 0:
        return None
    return (int(M['m10'] / M['m00']), int(M['m01'] / M['m00']), cv2.contourArea(largest))


def detect_tokens(frame):
    """
    Detect green, red(pink), and yellow tokens on the ROAD.
    Crops to the lower 70% of the frame (tokens sit on the road, the HUD/sky
    are in the top 30%). Returns centers in FULL-FRAME coordinates.
    """
    h, w = frame.shape[:2]
    y0 = int(h * 0.30)                 # drop sky + HUD score box
    roi = frame[y0:, :]
    area = roi.shape[0] * roi.shape[1]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gm = cv2.inRange(hsv, np.array(_HSV_GREEN[0]),  np.array(_HSV_GREEN[1]))
    ym = cv2.inRange(hsv, np.array(_HSV_YELLOW[0]), np.array(_HSV_YELLOW[1]))
    rm = (cv2.inRange(hsv, np.array(_HSV_RED_LO[0]), np.array(_HSV_RED_LO[1])) |
          cv2.inRange(hsv, np.array(_HSV_RED_HI[0]), np.array(_HSV_RED_HI[1])))

    # Morphological open removes single-pixel speckle noise.
    k = np.ones((3, 3), np.uint8)
    gm = cv2.morphologyEx(gm, cv2.MORPH_OPEN, k)
    rm = cv2.morphologyEx(rm, cv2.MORPH_OPEN, k)
    ym = cv2.morphologyEx(ym, cv2.MORPH_OPEN, k)

    def to_full(res):
        if res is None:
            return None
        cx, cy, a = res
        return (cx, cy + y0, a)        # map cy back to full-frame coordinates

    return {
        'green':  to_full(_largest_contour_center(gm, area)),
        'red':    to_full(_largest_contour_center(rm, area)),
        'yellow': to_full(_largest_contour_center(ym, area)),
    }


def detect_lane_deviation(frame):
    """
    Estimate lateral deviation from lane center using Canny + Hough on the
    lower portion of the frame. Returns float in [-1, 1] or None.
    """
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
    """
    EV1 Darkness: only triggers on a SUDDEN sharp brightness drop versus the
    recent running average -- NOT on the permanently dark night theme.
    """
    global _brightness_history
    if frame is None:
        return False
    current = float(frame.mean())
    _brightness_history.append(current)
    if len(_brightness_history) > 90:
        _brightness_history.pop(0)
    if len(_brightness_history) < 60:
        return False
    recent_avg = float(np.mean(_brightness_history[:-5]))  # exclude the last few
    return current < recent_avg * 0.55


def detect_rear_threat(back_frame):
    """
    EV3/EV4 Chasing car: detect a real car directly behind -- a LARGE, SOLID
    blob in the bottom-center of the back camera. Chevron road signs are small,
    off to the sides, and thin/hollow, so the size + solidity test rejects them.
    """
    if back_frame is None:
        return False
    h, w = back_frame.shape[:2]
    roi  = back_frame[int(h * 0.45):int(h * 0.95), int(w * 0.35):int(w * 0.65)]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = roi.shape[0] * roi.shape[1]
    for c in cnts:
        area = cv2.contourArea(c)
        if area < roi_area * 0.25:          # must fill a big part of the strip
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        if hull_area == 0:
            continue
        if (area / hull_area) > 0.80:       # solid blob = car, not a thin arrow
            return True
    return False


# ---------------------------------------------------------------------------
# V3.0 - Golden Lane (EV5)
# ---------------------------------------------------------------------------
try:
    import pytesseract
    # If Tesseract isn't on PATH, uncomment and set the path:
    # pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    _OCR_AVAILABLE = True
except Exception:
    _OCR_AVAILABLE = False

# !!! TUNE on game day: where the flashed lane-number text appears (fractions of frame).
_GL_TEXT_ROI = (0.05, 0.30, 0.20, 0.80)   # (y1, y2, x1, x2)


def detect_golden_lane_text(frame):
    """
    EV5: read the flashed lane-number instruction via OCR.
    Returns an int lane number (1-9) or None. Least reliable detector -- tune
    _GL_TEXT_ROI and the threshold against the real event.
    """
    if frame is None or not _OCR_AVAILABLE:
        return None
    h, w = frame.shape[:2]
    y1, y2, x1, x2 = _GL_TEXT_ROI
    roi = frame[int(h * y1):int(h * y2), int(w * x1):int(w * x2)]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
    config = "--psm 7 -c tessedit_char_whitelist=0123456789"
    try:
        text = pytesseract.image_to_string(thresh, config=config).strip()
    except Exception:
        return None
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return None
    try:
        lane = int(digits[0])
        if 1 <= lane <= 9:
            return lane
    except ValueError:
        pass
    return None


def count_lanes(frame):
    """Estimate total lane count from vertical lane-divider lines. Returns int>=1 or None."""
    if frame is None:
        return None
    h, w    = frame.shape[:2]
    roi     = frame[int(h * 0.55):h, :]
    gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 50, 150)
    lines   = cv2.HoughLinesP(edges, 1, np.pi / 180,
                              threshold=30, minLineLength=30, maxLineGap=80)
    if lines is None:
        return None
    xs = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            xs.append(x1); continue
        if abs((y2 - y1) / (x2 - x1)) < 0.5:
            continue
        xs.append((x1 + x2) // 2)
    if not xs:
        return None
    xs.sort()
    clusters = [[xs[0]]]
    for x in xs[1:]:
        if x - clusters[-1][-1] < w * 0.08:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    return max(1, len(clusters) + 1)


def estimate_current_lane(frame, total_lanes):
    """Estimate which lane (1-indexed from left) the car is in. Returns int or None."""
    if frame is None or not total_lanes or total_lanes < 1:
        return None
    w = frame.shape[1]
    car_x = w // 2
    lane_width = w / total_lanes
    return max(1, min(total_lanes, int(car_x // lane_width) + 1))