import threading
import time
import ctypes

# Shared data between all tasks
shared_data = {
    'latest_front_frame': None,
    'latest_back_frame':  None,
    'steering_input':     0.0,
    'acceleration_input': 0.0,

    # --- V3.0 event + scoring state ---
    'golden_lane_target':   None,   # lane number flashed by Golden Lane event
    'golden_lane_deadline': 0.0,    # time.time() when the 5s window expires
    'current_lane':         None,   # estimated lane the car is currently in
    'events_passed':        set(),  # event names passed at least once
}
data_lock  = threading.Lock()
stop_event = threading.Event()      # set this to stop all tasks

# Game start timestamp (set by network layer when control client connects)
game_start_time = [0.0]             # list wrapper so it's mutable across modules


class TaskPriority:
    HIGH   = 1
    MEDIUM = 2
    LOW    = 3


class RTTask(threading.Thread):
    def __init__(self, name, period, priority, execute_func):
        super().__init__()
        self.name         = name
        self.period       = period
        self.priority     = priority
        self.execute_func = execute_func
        self.daemon       = True

    def run(self):
        print(f"[{self.name}] Started | Period: {self.period}s | Priority: {self.priority}")
        try:
            handle = ctypes.windll.kernel32.GetCurrentThread()
            if   self.priority == TaskPriority.HIGH:   ctypes.windll.kernel32.SetThreadPriority(handle,  2)
            elif self.priority == TaskPriority.MEDIUM: ctypes.windll.kernel32.SetThreadPriority(handle,  0)
            elif self.priority == TaskPriority.LOW:    ctypes.windll.kernel32.SetThreadPriority(handle, -2)
        except Exception:
            pass

        while not stop_event.is_set():
            start_time = time.time()
            self.execute_func()
            sleep_time = self.period - (time.time() - start_time)
            if sleep_time > 0:
                time.sleep(sleep_time)