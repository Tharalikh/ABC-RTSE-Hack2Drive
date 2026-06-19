import threading
import time
import cv2
from rt_framework import (shared_data, data_lock, stop_event,
                          RTTask, TaskPriority, game_start_time)
from network import (setup_cameras, setup_control_server,
                     read_front_camera_task, read_back_camera_task,
                     send_controls_task)
from controller import processing_task

GAME_DURATION = 180.0   # V3.0: 3 minutes

if __name__ == '__main__':
    print("Initializing RTSE Sample Drive V3.0...")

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
                front     = shared_data['latest_front_frame']
                back      = shared_data['latest_back_frame']
                gl_target = shared_data['golden_lane_target']
                cur_lane  = shared_data['current_lane']
                passed    = set(shared_data['events_passed'])

            elapsed = time.time() - game_start_time[0] if game_start_time[0] > 0 else 0.0

            if front is not None:
                disp = cv2.resize(front, (640, 480))
                hud = f"T:{elapsed:5.1f}/{GAME_DURATION:.0f}s  passed:{len(passed)}/4"
                if gl_target is not None:
                    hud += f"  GOLD->lane {gl_target} (cur {cur_lane})"
                cv2.putText(disp, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
                cv2.imshow("Front Camera", disp)
            if back is not None:
                cv2.imshow("Back Camera", cv2.resize(back, (640, 480)))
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