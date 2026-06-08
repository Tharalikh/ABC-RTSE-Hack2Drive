# Hack2Drive 2026 — RTSE Phase 1

A real-time autonomous driving client for the Hack2Drive 2026 hackathon. The Python script connects to a Unity simulation environment, processes live camera feeds using computer vision, and sends steering/acceleration commands back — all concurrently under strict timing constraints.

---

## What This Does

```
Unity Simulator ──(JPEG stream, port 8080)──► ReadFrontCamera ──► shared_data
                ──(JPEG stream, port 8082)──► ReadBackCamera  ──► shared_data
                                                                        │
                                                                  ProcessingTask
                                                              (token detect + lane detect)
                                                                        │
                                                                  SendControls ──► port 8081 ──► Simulator
```

Four concurrent real-time tasks run on fixed 5ms periods:

| Task | Period | Priority | Role |
|---|---|---|---|
| ReadFrontCamera | 5 ms | HIGH | Fetch front camera frame |
| ReadBackCamera | 5 ms | HIGH | Fetch back camera frame |
| Processing | 5 ms | MEDIUM | Detect tokens + decide controls |
| SendControls | 5 ms | HIGH | Transmit steering & acceleration |

---

## Game Rules (Phase 1)

**Objective:** Travel the furthest distance in 60 seconds.

### Token Effects

| Token | Effect |
|---|---|
| Green | +10% speed |
| Red | −20% speed |
| Yellow | Random debuff: hidden tokens, invisible tokens, camera delay, action delay, or corrupted input |

### Events

- A faster car appears behind — switch lanes or take a −50% speed penalty on collision.
- A police car appears — take the next red token or get −50% speed.
- Brightness drops below 50% — all tokens become Yellow until the light is turned on (green tokens only give +5% while lit).

---

## Project Structure

```
hack2drive/
├── README.md
├── RTSE_Phase_1_V1.0/
│   ├── sample_drive.py        # Autonomous driving client (main entry point)
│   ├── test_communication.py  # Manual WASD control for testing the connection
│   ├── requirements.txt       # Python dependencies
│   └── explanation.md         # Detailed code walkthrough
└── Hack2Drive_2026-RTSE_Phase_1_V1.0/
    ├── RTSE_Phase_1_V0.5_source/  # Unity project source (Phase 1)
    ├── RTSE_Phase_2_V0.5_source/  # Unity project source (Phase 2)
    ├── Phase_1_game.gif
    └── Phase_2_game.gif
```

---

## Requirements

- **Python 3.10+** (Windows only — the real-time scheduler uses `ctypes.windll` for thread priorities)
- **Unity** (to run the simulator)

---

## Setup

### 1. Create and activate a virtual environment

```bash
cd RTSE_Phase_1_V1.0
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` installs:

| Package | Purpose |
|---|---|
| `opencv-python` | Camera frame decoding and computer vision |
| `numpy` | Array operations for image processing |
| `keyboard` | Key detection (used in `test_communication.py`) |

---

## How to Run

### Step 1 — Launch the Unity simulator

Open the Unity project from `Hack2Drive_2026-RTSE_Phase_1_V1.0/RTSE_Phase_1_V0.5_source/` in Unity Editor and press **Play**. The simulator will start streaming camera feeds and wait for a control connection.

### Step 2 — Run the autonomous client

```bash
cd RTSE_Phase_1_V1.0
venv\Scripts\activate
python sample_drive.py
```

The script will:
1. Start a control server on port `8081` (the simulator connects to you)
2. Connect to the front camera on port `8080` and back camera on `8082`
3. Launch four concurrent real-time tasks
4. Display live front and back camera windows

Press `Ctrl+C` to stop cleanly.

---

### (Optional) Manual control for testing

If you want to verify the simulator connection before running autonomously, use the manual test script:

```bash
python test_communication.py
```

Control the car with **WASD**:

| Key | Action |
|---|---|
| `W` | Accelerate forward |
| `S` | Reverse |
| `A` | Steer left |
| `D` | Steer right |
| `Q` | Quit |

---

## Network Protocol

| Port | Direction | Purpose |
|---|---|---|
| 8080 | Python connects → simulator | Front camera JPEG stream |
| 8082 | Python connects → simulator | Back camera JPEG stream |
| 8081 | Python listens ← simulator | Control commands |

All traffic is TCP on `127.0.0.1`.

- **Camera frames** are prefixed with a 4-byte little-endian integer giving the JPEG payload size.
- **Control commands** are two 32-bit floats: `struct.pack('ff', steering, acceleration)` where each value is in `[-1.0, 1.0]`.

---

## How the Autonomy Works

### Token Detection — HSV Color Masking

Each frame is converted to HSV (Hue-Saturation-Value) color space, which separates color from brightness and makes detection robust under varying lighting.

| Token | Hue Range | Notes |
|---|---|---|
| Green | 40–80° | Pure green band |
| Yellow | 20–35° | Yellow-orange band |
| Red | 0–10° and 170–180° | Red wraps around 0° in HSV, so two ranges are needed |

The largest contour above 500 px² is accepted as the detected token. Its centroid pixel position is used directly for steering.

### Lane Deviation Detection

1. Crops the bottom 45% of the frame (sky/horizon is irrelevant)
2. Grayscale → Gaussian blur → Canny edge detection
3. Hough Line Transform finds straight segments
4. Lines are classified as left or right based on their horizontal midpoint
5. Deviation is computed as `(lane_center − frame_center) / frame_center` — normalized to `[-1.0, 1.0]`
   - `0.0` = perfectly centered
   - Negative = car drifted right, steer right
   - Positive = car drifted left, steer left

### Control Decision Priority

| Priority | Condition | Action |
|---|---|---|
| 1 (highest) | Green token visible | Steer toward it: `steering = (token_x − center) / center` |
| 2 | Red token visible | Steer away: `steering = −(token_x − center) / center` |
| 3 (lowest) | No tokens | Follow lane: `steering = lane_deviation × 1.5` |

Acceleration is always `1.0` (full throttle). Speed modulation from tokens is handled by the simulator.

---

## Real-Time Task Framework

The `RTTask` class (inherits `threading.Thread`) implements the classic periodic task model from real-time systems:

```
loop:
    start = now()
    execute_func()
    elapsed = now() - start
    sleep(period - elapsed)   ← maintain consistent cycle rate
```

Thread priorities are set at the OS level via `ctypes.windll.kernel32.SetThreadPriority`:

| Priority | Windows Value |
|---|---|
| HIGH | +2 |
| MEDIUM | 0 |
| LOW | −2 |

---

## Modifying the Code

The sections marked `# Do not change this in your code` are the real-time framework and network setup. Your code goes in:

- **Detection helpers** — improve `detect_tokens`, `detect_lane_deviation`, `decide_controls`
- **Task implementations** — extend `processing_task` with new perception logic
- **Main scheduler** — adjust task periods or priorities to tune responsiveness

---

## Troubleshooting

**"Connecting to Cameras..." never resolves**
The Unity simulator is not running yet. The script retries automatically every second — start the simulator first, then run the script.

**Control server keeps waiting**
The simulator has not connected to port `8081`. Make sure Unity is in Play mode and configured to connect to `127.0.0.1:8081`.

**`keyboard` module fails to detect keys**
Run the terminal as Administrator. The `keyboard` library requires elevated permissions on Windows.

**High latency / low frame rate**
Disable the camera display windows by commenting out the `cv2.imshow` calls in `read_single_camera()` ([sample_drive.py:318](RTSE_Phase_1_V1.0/sample_drive.py#L318)). They add rendering overhead that can affect real-time performance.
