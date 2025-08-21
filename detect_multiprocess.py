# === CONFIG ===
import multiprocessing
import cv2
import time
import requests
from ultralytics import YOLO
import numpy as np
import torch
import os
from datetime import datetime, timezone


MODEL_PATH = "yolo11n.pt"
API_KEY = "jagaprotel2025985912aaaca45fb65dd67c74e989722d6ae8717b6eff924eb684a13e"
BASE_URL = "http://10.125.145.145:8080"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

IP_CAMERAS = {
  "camera_1": {"rtsp": "rtsp://admin:password@192.168.1.10:554/stream1", "camera_id": 3},
  "camera_2": {"rtsp": "rtsp://admin:password@192.168.1.11:554/stream1", "camera_id": 4},
  # Tambahkan kamera lainnya sesuai kebutuhan
}

# === Load YOLO Model ===
yolo_model = YOLO(MODEL_PATH)

# === Utilities ===
def get_current_time():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def is_motor_under_person(p_box, m_box, x_thresh=0.5):
  x1p, y1p, x2p, y2p = p_box
  x1m, y1m, x2m, y2m = m_box
  x_overlap = max(0, min(x2p, x2m) - max(x1p, x1m))
  return x_overlap / max(x2p - x1p, 1) > x_thresh and ((y1m + y2m) / 2) > ((y1p + y2p) / 2)

def send_detection_to_api(camera_id, person_img, motor_img):
  try:
    _, person_bytes = cv2.imencode('.jpg', person_img)
    _, motor_bytes = cv2.imencode('.jpg', motor_img)
    payload = {
      "camera_id": (None, str(camera_id)),
      "person_image": ("person.jpg", person_bytes.tobytes(), "image/jpeg"),
      "motorcycle_image": ("motor.jpg", motor_bytes.tobytes(), "image/jpeg"),
      "timestamp": (None, get_current_time())
    }
    headers = {"X-API-Key": API_KEY}
    res = requests.post(f"{BASE_URL}/api/detected", files=payload, headers=headers)
    print(f"API [{res.status_code}]: {res.text}")
  except Exception as e:
    print("API error:", e)

# === Worker for each IP camera ===
def camera_worker(rtsp_url, camera_id):
  print(f"[Worker-{camera_id}] Starting stream")
  cap = cv2.VideoCapture(rtsp_url)
  seen_ids = set()
  prev_time = time.time()
  fps_interval = 1.0 / 5  # Target 5 FPS

  while cap.isOpened():
    current_time = time.time()
    if current_time - prev_time < fps_interval:
      continue
    prev_time = current_time

    ret, frame = cap.read()
    if not ret:
      print(f"[Worker-{camera_id}] Stream ended or error")
      break

    results = yolo_model.track(frame, persist=True, verbose=False)[0]
    if results.boxes.id is None:
      continue

    track_ids = results.boxes.id.int().cpu().tolist()
    classes = results.boxes.cls.int().cpu().tolist()
    boxes = results.boxes.xyxy.cpu().tolist()

    persons = [(tid, box) for tid, cls, box in zip(track_ids, classes, boxes) if cls == 0]
    motors = [(tid, box) for tid, cls, box in zip(track_ids, classes, boxes) if cls == 3]

    for pid, p_box in persons:
      if pid in seen_ids:
        continue
      for _, m_box in motors:
        if is_motor_under_person(p_box, m_box):
          crop_p = frame[int(p_box[1]):int(p_box[3]), int(p_box[0]):int(p_box[2])]
          crop_m = frame[int(m_box[1]):int(m_box[3]), int(m_box[0]):int(m_box[2])]
          if crop_p.size < 300 or crop_m.size < 300:
            continue
          seen_ids.add(pid)
          send_detection_to_api(camera_id, crop_p, crop_m)
          print(f"[Worker-{camera_id}] Sent detection for person ID {pid}")
          break

  cap.release()
  print(f"[Worker-{camera_id}] Stream closed")

# === Stream Manager ===
def start_stream_manager():
  processes = []
  for cam_name, cam_info in IP_CAMERAS.items():
    p = multiprocessing.Process(target=camera_worker, args=(cam_info["rtsp"], cam_info["camera_id"]))
    p.start()
    processes.append(p)
  for p in processes:
    p.join()

if __name__ == '__main__':
  multiprocessing.set_start_method('spawn') 
  start_stream_manager()
