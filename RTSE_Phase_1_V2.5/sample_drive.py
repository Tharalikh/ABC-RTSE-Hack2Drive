import threading
import time
from rt_framework import RTTask, TaskPriority, stop_event
from network import (setup_cameras, setup_control_server,
                     read_front_camera_task, read_back_camera_task,
                     send_controls_task)
from controller import processing_task

if __name__ == '__main__':
    print("Initializing RTSE Modular Drive...")
    
    # Initialize network connections in background threads
    threading.Thread(target=setup_control_server, daemon=True).start()
    threading.Thread(target=setup_cameras, daemon=True).start()
    
    print("\n--- Starting Real-Time Tasks (awaiting connections dynamically) ---\n")
    
    # Define tasks with explicit Scheduling parameters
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
        while not stop_event.is_set():
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nKeyboard Interrupt detected. Stopping system...")
        stop_event.set()

    # Join tasks
    t_front_camera.join()
    t_back_camera.join()
    t_processing.join()
    t_controls.join()
    
    # Clean up sockets
    import network
    if network.front_camera_sock:
        network.front_camera_sock.close()
    if network.back_camera_sock:
        network.back_camera_sock.close()
    if network.control_conn:
        network.control_conn.close()
    print("System terminated cleanly.")
