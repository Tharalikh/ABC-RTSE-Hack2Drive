import threading
import time
import ctypes

# Shared data between all tasks
shared_data = {
    'latest_front_frame': None,
    'latest_back_frame':  None,
    'steering_input':     0.0,
    'acceleration_input': 0.0,
}
data_lock  = threading.Lock()
stop_event = threading.Event()   # set this to stop all tasks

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
