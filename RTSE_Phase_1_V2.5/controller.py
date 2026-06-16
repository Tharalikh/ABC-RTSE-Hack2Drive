import numpy as np
from rt_framework import shared_data, data_lock
from detection import (detect_tokens, detect_lane_deviation,
                        detect_darkness, detect_rear_threat)

_chasing_steer_timer = 0.0

def decide_controls(frame_width, tokens, lane_deviation, rear_threat=False, darkness=False):
    """
    Priority:
      1. Challenge 1 — darkness    → acceleration = -1.0
      2. Challenge 2 — chasing car → hard lane change held for 1.5s
      3. Challenge 3 — police car  → steer toward red token
      4. Normal                    → green > avoid red > avoid yellow > follow lane
    """
    global _chasing_steer_timer
    mid_x  = frame_width / 2
    green  = tokens.get('green')
    red    = tokens.get('red')
    yellow = tokens.get('yellow')

    if darkness:
        return 0.0, -1.0

    if rear_threat:
        if red is not None:
            rx, _, _ = red
            return float(np.clip(-((rx - mid_x) / mid_x), -1.0, 1.0)), 1.0
        else:
            _chasing_steer_timer = 1.5
            return 1.0, 1.0

    if _chasing_steer_timer > 0:
        _chasing_steer_timer -= 0.005
        return 1.0, 1.0

    steering = 0.0
    if green is not None:
        gx, _, _ = green
        steering = -((gx - mid_x) / mid_x)
    elif red is not None:
        rx, _, _ = red
        steering = (rx - mid_x) / mid_x
    elif yellow is not None:
        yx, _, _ = yellow
        steering = (yx - mid_x) / mid_x
    elif lane_deviation is not None:
        steering = -lane_deviation * 1.5

    return float(np.clip(steering, -1.0, 1.0)), 1.0


def processing_task():
    with data_lock:
        front_frame = shared_data['latest_front_frame']
        back_frame  = shared_data['latest_back_frame']
    if front_frame is None:
        return
    _, frame_w  = front_frame.shape[:2]
    darkness    = detect_darkness(front_frame)
    rear_threat = detect_rear_threat(back_frame)
    tokens      = detect_tokens(front_frame)
    lane_dev    = detect_lane_deviation(front_frame)
    steering, acceleration = decide_controls(frame_w, tokens, lane_dev, rear_threat, darkness)
    with data_lock:
        shared_data['steering_input']     = steering
        shared_data['acceleration_input'] = acceleration
