import socket
import threading
import struct
import cv2
import numpy as np
import time
import keyboard
import select
import ctypes

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
CAMERA_HOST = '127.0.0.1'
FRONT_CAMERA_PORT = 8080
BACK_CAMERA_PORT = 8082
CONTROL_HOST = '127.0.0.1'
CONTROL_PORT = 8081

# Shared Resources with Mutex Lock for Concurrency
shared_data = {
    'latest_front_frame': None,
    'latest_back_frame': None,
    'steering_input' : 0.0,
    'acceleration_input' : 0.0
}
data_lock = threading.Lock()
is_running = True

# ---------------------------------------------------------
# Real-Time Scheduling Framework (Do not change this in your code)
# ---------------------------------------------------------
class TaskPriority:
    HIGH = 1
    MEDIUM = 2
    LOW = 3

class RTTask(threading.Thread):
    """
    Real-Time Task implementing:
    - Concurrency (inherits threading.Thread)
    - Task Period (enforced in run loop)
    - Task Priority (logical priority assigned)
    """
    def __init__(self, name, period, priority, execute_func):
        super().__init__()
        self.name = name
        self.period = period
        self.priority = priority
        self.execute_func = execute_func
        self.daemon = True

    def run(self):
        print(f"[{self.name}] Started | Period: {self.period}s | Priority: {self.priority}")
        try:
            handle = ctypes.windll.kernel32.GetCurrentThread()
            if self.priority == TaskPriority.HIGH:
                ctypes.windll.kernel32.SetThreadPriority(handle, 2)
            elif self.priority == TaskPriority.MEDIUM:
                ctypes.windll.kernel32.SetThreadPriority(handle, 0)
            elif self.priority == TaskPriority.LOW:
                ctypes.windll.kernel32.SetThreadPriority(handle, -2)
        except Exception as e:
            pass

        while is_running:
            start_time = time.time()
            self.execute_func()
            exec_time = time.time() - start_time
            sleep_time = self.period - exec_time
            
            if sleep_time > 0:
                time.sleep(sleep_time)

# ---------------------------------------------------------
# Network Connection Setup (Do not change this in your code)
# ---------------------------------------------------------
front_camera_sock = None
back_camera_sock = None
control_conn = None

def setup_cameras():
    global front_camera_sock, back_camera_sock
    
    print("Connecting to Cameras...")
    front_connected = False
    back_connected = False
    
    while is_running and not (front_connected and back_connected):
        if not front_connected:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(1.0)
                s.connect((CAMERA_HOST, FRONT_CAMERA_PORT))
                front_camera_sock = s
                print("Connected to Front Camera successfully.")
                front_connected = True
            except Exception:
                pass
                
        if not back_connected:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(1.0)
                s.connect((CAMERA_HOST, BACK_CAMERA_PORT))
                back_camera_sock = s
                print("Connected to Back Camera successfully.")
                back_connected = True
            except Exception:
                pass
                
        if not (front_connected and back_connected):
            time.sleep(1)

def setup_control_server():
    global control_conn
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((CONTROL_HOST, CONTROL_PORT))
    server_sock.listen()
    server_sock.settimeout(1.0)
    print(f"Control server listening on {CONTROL_HOST}:{CONTROL_PORT}")
    
    while is_running:
        try:
            conn, addr = server_sock.accept()
            print(f"Control client connected from {addr}")
            control_conn = conn
            break
        except socket.timeout:
            continue

# ---------------------------------------------------------
# Detection Helpers
# ---------------------------------------------------------

# HSV color ranges for token detection
_HSV_GREEN  = ([40,  60,  60], [80,  255, 255])
_HSV_YELLOW = ([20, 100, 100], [35,  255, 255])
_HSV_RED_LO = ([0,  120,  70], [10,  255, 255])  # Red wraps in HSV
_HSV_RED_HI = ([170, 120, 70], [180, 255, 255])

MIN_TOKEN_AREA = 500  # Minimum contour area (px²) to treat as a real token


def _largest_contour_center(mask):
    """Return (cx, cy, area) of the largest contour in mask, or None if below MIN_TOKEN_AREA."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < MIN_TOKEN_AREA:
        return None
    M = cv2.moments(largest)
    if M['m00'] == 0:
        return None
    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])
    return (cx, cy, area)


def detect_tokens(frame):
    """
    Detect green, red, and yellow tokens in frame using HSV color masks.
    Returns dict: {'green': (cx, cy, area) or None, 'red': ..., 'yellow': ...}
    """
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
    """
    Estimate the car's lateral deviation from the lane center.
    Returns a float in [-1.0, 1.0] (negative = car is left of center, steer right),
    or None if no lane lines are found.
    """
    h, w = frame.shape[:2]

    # Region of interest: lower 45% of the frame where lane lines are visible
    roi = frame[int(h * 0.55):h, :]

    gray    = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 50, 150)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=30, minLineLength=30, maxLineGap=80)
    if lines is None:
        return None

    mid_x = w // 2
    left_xs, right_xs = [], []

    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.3:  # Ignore near-horizontal noise
            continue
        center_x = (x1 + x2) // 2
        if center_x < mid_x:
            left_xs.append(center_x)
        else:
            right_xs.append(center_x)

    if not left_xs and not right_xs:
        return None

    left_x  = float(np.mean(left_xs))  if left_xs  else 0.0
    right_x = float(np.mean(right_xs)) if right_xs else float(w)

    lane_center = (left_x + right_x) / 2
    deviation   = (lane_center - mid_x) / mid_x  # Normalized to [-1, 1]
    return float(np.clip(deviation, -1.0, 1.0))


def decide_controls(frame_width, tokens, lane_deviation):
    """
    Compute steering and acceleration from token positions and lane deviation.

    Priority:
      1. Steer toward green token  (collect it for +10% speed)
      2. Steer away from red token (avoid −20% speed penalty)
      3. Follow lane center        (stay on road)

    Returns (steering, acceleration) each in [-1.0, 1.0].
    """
    acceleration = 1.0  # Always drive forward at full throttle
    steering     = 0.0
    mid_x        = frame_width / 2

    green  = tokens.get('green')
    red    = tokens.get('red')

    if green is not None:
        gx, _, _ = green
        steering = -((gx - mid_x) / mid_x)           # Positive = token is to the right

    elif red is not None:
        rx, _, _ = red
        deviation = (rx - mid_x) / mid_x
        steering  = deviation                     # Steer away from red token

    elif lane_deviation is not None:
        steering = -lane_deviation * 1.5            # Amplify small deviations slightly

    return float(np.clip(steering, -1.0, 1.0)), acceleration


# ---------------------------------------------------------
# Task Implementations (This is where you write your tasks)
# ---------------------------------------------------------

def read_single_camera(sock, window_name, data_key):
    #This function reads the latest frame from the camera socket and stores it in the shared data
    if sock is None:
        return
        
    try:
        latest_frame_data = None
        sock.settimeout(None)
        length_bytes = sock.recv(4)
        if not length_bytes:
            return
            
        image_length = int.from_bytes(length_bytes, 'little')
        received_bytes = b''
        while len(received_bytes) < image_length and is_running:
            packet = sock.recv(image_length - len(received_bytes))
            if not packet:
                break
            received_bytes += packet
            
        if len(received_bytes) == image_length:
            latest_frame_data = received_bytes
            
        while is_running:
            readable, _, _ = select.select([sock], [], [], 0.0)
            if not readable:
                break
                
            sock.settimeout(1.0)
            length_bytes = sock.recv(4)
            if not length_bytes:
                return
            image_length = int.from_bytes(length_bytes, 'little')
            received_bytes = b''
            while len(received_bytes) < image_length and is_running:
                packet = sock.recv(image_length - len(received_bytes))
                if not packet:
                    break
                received_bytes += packet
                
            if len(received_bytes) == image_length:
                latest_frame_data = received_bytes
                
        if latest_frame_data is not None:
            np_arr = np.frombuffer(latest_frame_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is not None:
                with data_lock:
                    shared_data[data_key] = frame
                
                # You may disable this if you don't need to display the frames / This could effect the fps
                frame_resized = cv2.resize(frame, (640, 480))
                cv2.imshow(window_name, frame_resized)
                cv2.waitKey(1)
                
    except Exception:
        pass

def read_front_camera_task():
    read_single_camera(front_camera_sock, "Front Camera", 'latest_front_frame')

def read_back_camera_task():
    read_single_camera(back_camera_sock, "Back Camera", 'latest_back_frame')

def processing_task():
    with data_lock:
        front_frame = shared_data['latest_front_frame']

    if front_frame is None:
        return

    _, frame_w = front_frame.shape[:2]

    tokens        = detect_tokens(front_frame)
    lane_deviation = detect_lane_deviation(front_frame)
    steering, acceleration = decide_controls(frame_w, tokens, lane_deviation)

    with data_lock:
        shared_data['steering_input']     = steering
        shared_data['acceleration_input'] = acceleration

def send_controls_task():
    global control_conn
    if control_conn is None:
        return

    with data_lock:
        steering_input     = shared_data['steering_input']
        acceleration_input = shared_data['acceleration_input']

    try:
        data = struct.pack('ff', steering_input, acceleration_input)
        control_conn.sendall(data)
    except Exception as e:
        print(f"Control send error: {e}")
        control_conn = None


# ---------------------------------------------------------
# Main (Scheduler Initialization)
# ---------------------------------------------------------
if __name__ == '__main__':
    print("Initializing RTSE Sample Drive...")
    
    # Initialize network connections
    threading.Thread(target=setup_control_server, daemon=True).start()
    threading.Thread(target=setup_cameras, daemon=True).start()
    
    print("\n--- Starting Real-Time Tasks (awaiting connections dynamically) ---\n")
    
    # This is where you define tasks with explicit Scheduling parameters (Concurrency, Priority, Period)
    # Period refers to the period of execution of the task in seconds
    # Priority refers to the priority of the task, higher priority means higher priority
    # Concurrency refers to the number of instances of the task that can run at the same time
    t_front_camera = RTTask("ReadFrontCamera", period=0.005, priority=TaskPriority.HIGH, execute_func=read_front_camera_task)
    t_back_camera = RTTask("ReadBackCamera", period=0.005, priority=TaskPriority.HIGH, execute_func=read_back_camera_task)
    t_processing = RTTask("Processing", period=0.005, priority=TaskPriority.MEDIUM, execute_func=processing_task)
    t_controls = RTTask("SendControls", period=0.005, priority=TaskPriority.HIGH, execute_func=send_controls_task)
    
    # Start tasks to run concurrently
    t_front_camera.start()
    t_back_camera.start()
    t_processing.start()
    t_controls.start()
    
    try:
        # You need this to keep the main thread alive, otherwise the program will exit immediately
        while is_running:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nKeyboard Interrupt detected. Stopping system...")
        is_running = False

    # This is to make sure that the tasks are terminated cleanly
    t_front_camera.join()
    t_back_camera.join()
    t_processing.join()
    t_controls.join()
    
    # This is to close all the connections
    if front_camera_sock:
        front_camera_sock.close()
    if back_camera_sock:
        back_camera_sock.close()
    if control_conn:
        control_conn.close()
    cv2.destroyAllWindows()
    print("System terminated cleanly.")
