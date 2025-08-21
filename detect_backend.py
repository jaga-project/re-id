from ultralytics import YOLO
import cv2
import os
import json
import numpy as np
from datetime import datetime, timezone
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
from concurrent.futures import ThreadPoolExecutor
import glob
import tensorflow_hub as hub
import tensorflow as tf
import torchreid
import torch
from torchvision import transforms
import requests
import cv2

timestamp_dict = {
  "alur_0_bme": "2025-06-26T20:23:45",
  "alur_1_keputih": "2025-06-26T20:26:45",
  "alur_2_sukarno": "2025-06-26T20:36:45",
  "alur_3_kenjeran": "2025-06-26T20:42:45",
  "alur_4_kedung": "2025-06-26T20:45:00",
  "alur_5_suramadu": "2025-06-27T00:45:00",
  "alur_6_sampang": "2025-06-27T02:12:00",
  "kejawan": "2025-06-26T20:26:45",
  "kertajaya": "2025-06-26T20:39:45",
  "mulyos": "2025-06-26T20:42:45",
  "wonosari": "2025-06-27T00:58:00",
  "batoe": "2025-06-27T00:45:00",
  "baliga": "2025-06-23T01:59:00",
}

cam_dict = {
  "alur_0_bme": 3,
  "alur_1_keputih": 4,
  "alur_2_sukarno": 5,
  "alur_3_kenjeran": 6,
  "alur_4_kedung": 7,
  "alur_5_suramadu": 8,
  "alur_6_sampang": 9,
  "kejawan": 10,
  "kertajaya": 11,
  "mulyos": 12,
  "wonosari": 13,
  "batoe": 14,
  "baliga": 15,
}

key = "jagaprotel2025"

# === Konfigurasi Umum ===
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_URL = "http://10.4.140.195:8080"
VIDEO_DIR = "videos_2"
MODEL_PATH = "yolo11n.pt"

# === Load Model Deteksi & Re-ID ===
yolo_model = YOLO(MODEL_PATH)

# === Utilitas ===
def get_current_time(): return datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")

def to_utc_z(dt_str):
    # Jika sudah ada 'Z', anggap sudah UTC
    if dt_str.endswith('Z'):
        return dt_str
    # Jika format tanpa zona, asumsikan local dan konversi ke UTC
    dt = datetime.fromisoformat(dt_str)
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

def is_motor_under_person(p_box, m_box, x_thresh=0.5):
  x1p, y1p, x2p, y2p = p_box
  x1m, y1m, x2m, y2m = m_box
  x_overlap = max(0, min(x2p, x2m) - max(x1p, x1m))
  return x_overlap / max(x2p - x1p, 1) > x_thresh and ((y1m + y2m) / 2) > ((y1p + y2p) / 2)

def send_detection_to_api(base_url, camera_id, person_img, motor_img, video_name):
  try:
    _, person_bytes = cv2.imencode('.jpg', person_img)
    _, motor_bytes = cv2.imencode('.jpg', motor_img)
    payload = {
      "camera_id": (None, str(cam_dict.get(video_name, camera_id))),
      "person_image": ("person.jpg", person_bytes.tobytes(), "image/jpeg"),
      "motorcycle_image": ("motor.jpg", motor_bytes.tobytes(), "image/jpeg"),
      "timestamp": (None, to_utc_z(timestamp_dict.get(video_name, get_current_time())))
    }
    headers = {"X-API-Key": key}
    res = requests.post(f"{base_url}/api/detected", files=payload, headers=headers)
    print(f"API [{res.status_code}]: {res.text}")
  except Exception as e:
    print("API error:", e)

# === Proses Video ===
def process_video(video_path, camera_id):
  video_name = os.path.splitext(os.path.basename(video_path))[0]

  cap = cv2.VideoCapture(video_path)
  seen_ids = set()

  while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    results = yolo_model.track(frame, persist=True, verbose=False)[0]
    if results.boxes.id is None: continue

    track_ids = results.boxes.id.int().cpu().tolist()
    classes = results.boxes.cls.int().cpu().tolist()
    boxes = results.boxes.xyxy.cpu().tolist()

    persons = [(tid, box) for tid, cls, box in zip(track_ids, classes, boxes) if cls == 0]
    motors = [(tid, box) for tid, cls, box in zip(track_ids, classes, boxes) if cls == 3]

    for pid, p_box in persons:
      if pid in seen_ids: continue
      for _, m_box in motors:
        if is_motor_under_person(p_box, m_box):
          crop_p = frame[int(p_box[1]):int(p_box[3]), int(p_box[0]):int(p_box[2])]
          crop_m = frame[int(m_box[1]):int(m_box[3]), int(m_box[0]):int(m_box[2])]

          if crop_p.size < 300 or crop_m.size < 300: continue

          seen_ids.add(pid)
          send_detection_to_api(BASE_URL, camera_id, crop_p, crop_m, video_name)
          print(f"[{video_name}] Saved rider_{pid}")
          break

    cv2.imshow(video_name, results.plot())
    if cv2.waitKey(1) & 0xFF == ord('q'): break

  cap.release()
  cv2.destroyAllWindows()
  print(f"[{video_name}] Done")

def run_all_videos():
  video_files = glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))
  print(f"Found {len(video_files)} video(s)")
  with ThreadPoolExecutor(max_workers=1) as executor:
    for i, video in enumerate(video_files, 1):
      executor.submit(process_video, video, i)

if __name__ == '__main__':
  run_all_videos()
