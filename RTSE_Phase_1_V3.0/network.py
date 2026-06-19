import socket
import threading
import struct
import select
import time
import cv2
import numpy as np
from rt_framework import shared_data, data_lock, stop_event, game_start_time

CAMERA_HOST       = '127.0.0.1'
FRONT_CAMERA_PORT = 8080
BACK_CAMERA_PORT  = 8082
CONTROL_HOST      = '127.0.0.1'
CONTROL_PORT      = 8081

front_camera_sock = None
back_camera_sock  = None
control_conn      = None


def setup_cameras():
    global front_camera_sock, back_camera_sock
    print("Connecting to Cameras...")
    front_connected = back_connected = False
    while not stop_event.is_set() and not (front_connected and back_connected):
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
    while not stop_event.is_set():
        try:
            conn, addr = server_sock.accept()
            print(f"Control client connected from {addr}")
            control_conn = conn
            game_start_time[0] = time.time()   # V3.0: mark game start
            break
        except socket.timeout:
            continue


def _read_single_camera(sock, data_key):
    if sock is None:
        return
    try:
        sock.settimeout(None)
        length_bytes = sock.recv(4)
        if not length_bytes:
            return
        image_length   = int.from_bytes(length_bytes, 'little')
        received_bytes = b''
        while len(received_bytes) < image_length and not stop_event.is_set():
            packet = sock.recv(image_length - len(received_bytes))
            if not packet:
                break
            received_bytes += packet
        latest = received_bytes if len(received_bytes) == image_length else None

        while not stop_event.is_set():
            readable, _, _ = select.select([sock], [], [], 0.0)
            if not readable:
                break
            sock.settimeout(1.0)
            lb = sock.recv(4)
            if not lb:
                return
            il = int.from_bytes(lb, 'little')
            rb = b''
            while len(rb) < il and not stop_event.is_set():
                p = sock.recv(il - len(rb))
                if not p:
                    break
                rb += p
            if len(rb) == il:
                latest = rb

        if latest is not None:
            frame = cv2.imdecode(np.frombuffer(latest, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                with data_lock:
                    shared_data[data_key] = frame
    except Exception:
        pass


def read_front_camera_task():
    _read_single_camera(front_camera_sock, 'latest_front_frame')


def read_back_camera_task():
    _read_single_camera(back_camera_sock, 'latest_back_frame')


def send_controls_task():
    global control_conn
    if control_conn is None:
        return
    with data_lock:
        s = shared_data['steering_input']
        a = shared_data['acceleration_input']
    try:
        control_conn.sendall(struct.pack('ff', s, a))
    except Exception as e:
        print(f"Control send error: {e}")
        control_conn = None