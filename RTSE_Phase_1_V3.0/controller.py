import time
import numpy as np
from rt_framework import shared_data, data_lock
from detection import (detect_tokens, detect_lane_deviation,
                       detect_darkness, detect_rear_threat,
                       detect_golden_lane_text)

# Set False to silence the per-frame diagnostic print once everything works.
DEBUG = True

# ---------------------------------------------------------------------------
# GAME MECHANICS (from the Unity source, RTSE_Phase_1_V3.0):
#
#  * Camera stream is 320x240  -> mid_x = 160.
#  * 5 lanes at normalized road-X positions [-0.75,-0.375,0,0.375,0.75].
#  * Steering is EDGE-TRIGGERED: the game changes lane only when steering
#    crosses from |s|<0.5 to |s|>0.5. Holding +1.0 moves ONE lane then stops.
#    => We must send PULSES: +1 (or -1) for one cycle, then 0.0, with at least
#       steerCooldown (0.15s) between pulses.
#  * Tokens: 40% green / 30% red / 30% yellow. Collected by lane proximity.
#  * Faster-car event: NPC spawns in YOUR lane; dodge = move to ANY other lane.
#  * Police event: collect a RED token within the grace period.
#  * Darkness event: best response under game-day rules = brake (accel=-1.0).
# ---------------------------------------------------------------------------

MID_X          = 160.0
LANE_X         = [-0.75, -0.375, 0.0, 0.375, 0.75]
STEER_COOLDOWN = 0.07          # seconds between lane-change pulses (game uses 0.15)

# Internal lane-change state (module-level, persists across calls)
_last_pulse_time = 0.0
_est_lane        = 2           # best estimate of the car's current lane (starts center)


def _pixel_to_lane(cx, frame_width):
    """Map a token's pixel x to the nearest lane index 0..4."""
    nx = (cx - frame_width / 2) / (frame_width / 2)   # -1 (left) .. +1 (right)
    nx *= 0.75                                         # scale to road-X space
    return min(range(5), key=lambda i: abs(LANE_X[i] - nx))


def _lane_pulse(target_lane):
    """
    Emit a steering pulse to move ONE lane toward target_lane, respecting the
    game's edge-trigger + cooldown. Returns steering in {-1, 0, +1}.
    Updates the internal lane estimate when a pulse is emitted.
    """
    global _last_pulse_time, _est_lane
    now = time.time()
    if target_lane is None or target_lane == _est_lane:
        return 0.0
    if now - _last_pulse_time < STEER_COOLDOWN:
        return 0.0                      # still in cooldown -> send 0 (lets edge reset)
    direction = 1 if target_lane > _est_lane else -1
    _est_lane += direction
    _last_pulse_time = now
    return float(direction)


def decide_controls(frame_width, tokens, lane_deviation,
                    rear_threat=False, darkness=False, golden_target=None):
    """
    Returns (steering_pulse, acceleration).

    Priority (highest first):
      Darkness     -> brake fully
      Faster car   -> dodge: pulse to a different lane
      Golden Lane  -> pulse toward the instructed lane
      Normal       -> collect GREEN (pulse to its lane) > avoid RED/YELLOW lane
    """
    global _est_lane
    green  = tokens.get('green')
    red    = tokens.get('red')
    yellow = tokens.get('yellow')

    # --- Darkness: brake ---
    if darkness:
        return 0.0, -1.0

    # --- Faster car behind: must leave the current lane ---
    if rear_threat:
        target = _est_lane - 1 if _est_lane > 0 else _est_lane + 1
        return _lane_pulse(target), 1.0

    # --- Golden Lane: go to the instructed lane (target is 1-indexed -> 0-indexed) ---
    if golden_target is not None:
        tgt = max(0, min(4, golden_target - 1))
        return _lane_pulse(tgt), 1.0

    # --- Normal: chase green, else avoid bad token's lane ---
    if green is not None:
        gx, _, _ = green
        return _lane_pulse(_pixel_to_lane(gx, frame_width)), 1.0

    # No green: if a red/yellow sits in our lane, step away from it.
    bad = red if red is not None else yellow
    if bad is not None:
        bad_lane = _pixel_to_lane(bad[0], frame_width)
        if bad_lane == _est_lane:
            target = _est_lane - 1 if _est_lane > 0 else _est_lane + 1
            return _lane_pulse(target), 1.0

    return 0.0, 1.0


def processing_task():
    global _est_lane
    with data_lock:
        front_frame     = shared_data['latest_front_frame']
        back_frame      = shared_data['latest_back_frame']
        golden_target   = shared_data['golden_lane_target']
        golden_deadline = shared_data['golden_lane_deadline']
    if front_frame is None:
        return

    _, frame_w = front_frame.shape[:2]

    darkness    = detect_darkness(front_frame)
    rear_threat = detect_rear_threat(back_frame)
    tokens      = detect_tokens(front_frame)
    lane_dev    = detect_lane_deviation(front_frame)

    # Golden Lane window management (OCR-based, optional)
    now = time.time()
    new_target = detect_golden_lane_text(front_frame)
    if new_target is not None:
        golden_target   = new_target
        golden_deadline = now + 5.0
    if golden_target is not None and now > golden_deadline:
        golden_target = None

    steering, acceleration = decide_controls(
        frame_w, tokens, lane_dev, rear_threat, darkness, golden_target
    )

    with data_lock:
        if darkness:     shared_data['events_passed'].add('darkness')
        if rear_threat:  shared_data['events_passed'].add('chasing')
        if golden_target is not None: shared_data['events_passed'].add('golden_lane')
        if rear_threat and tokens.get('red') is not None:
            shared_data['events_passed'].add('police')
        shared_data['golden_lane_target']   = golden_target
        shared_data['golden_lane_deadline'] = golden_deadline
        shared_data['current_lane']         = _est_lane
        shared_data['steering_input']       = steering
        shared_data['acceleration_input']   = acceleration

    if DEBUG:
        g = f"G{tokens['green'][0]}"  if tokens['green']  else "G-"
        r = f"R{tokens['red'][0]}"    if tokens['red']    else "R-"
        y = f"Y{tokens['yellow'][0]}" if tokens['yellow'] else "Y-"
        gt = _pixel_to_lane(tokens['green'][0], frame_w) if tokens['green'] else '-'
        if darkness:       branch = "DARK"
        elif rear_threat:  branch = "DODGE"
        elif golden_target:branch = f"GOLD{golden_target}"
        elif tokens['green']: branch = f"GREEN->L{gt}"
        else:              branch = "SCAN"
        print(f"[{branch:10s}] {g:6s} {r:6s} {y:6s} estLane={_est_lane} steer={steering:+.0f}")