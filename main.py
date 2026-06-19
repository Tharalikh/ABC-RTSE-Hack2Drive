import threading
import time
import cv2
from rt_framework import shared_data, data_lock, stop_event, RTTask, TaskPriority
from network import (setup_cameras, setup_control_server,
                     read_front_camera_task, read_back_camera_task,
                     send_controls_task, front_camera_sock, back_camera_sock, control_conn)
from controller import processing_task

if __name__ == '__main__':
    print("Initializing RTSE Sample Drive V2.5...")

    threading.Thread(target=setup_control_server, daemon=True).start()
    threading.Thread(target=setup_cameras,        daemon=True).start()

    print("\n--- Starting Real-Time Tasks ---\n")

    t_front    = RTTask("ReadFrontCamera", period=0.005, priority=TaskPriority.HIGH,   execute_func=read_front_camera_task)
    t_back     = RTTask("ReadBackCamera",  period=0.005, priority=TaskPriority.HIGH,   execute_func=read_back_camera_task)
    t_proc     = RTTask("Processing",      period=0.005, priority=TaskPriority.MEDIUM, execute_func=processing_task)
    t_controls = RTTask("SendControls",    period=0.005, priority=TaskPriority.HIGH,   execute_func=send_controls_task)

    t_front.start(); t_back.start(); t_proc.start(); t_controls.start()

    try:
        while not stop_event.is_set():
            with data_lock:
                front = shared_data['latest_front_frame']
                back  = shared_data['latest_back_frame']
            if front is not None:
                cv2.imshow("Front Camera", cv2.resize(front, (640, 480)))
            if back is not None:
                cv2.imshow("Back Camera",  cv2.resize(back,  (640, 480)))
            cv2.waitKey(1)
            time.sleep(0.016)
    except KeyboardInterrupt:
        print("\nStopping...")
        stop_event.set()

    t_front.join(); t_back.join(); t_proc.join(); t_controls.join()

    import network
    if network.front_camera_sock: network.front_camera_sock.close()
    if network.back_camera_sock:  network.back_camera_sock.close()
    if network.control_conn:      network.control_conn.close()
    cv2.destroyAllWindows()
    print("System terminated cleanly.")
