from ultralytics import YOLO
import cv2
import os
import json
import numpy as np
from datetime import datetime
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
from dotenv import load_dotenv

load_dotenv()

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

key = os.getenv("API_KEY", "jagaprotel2025985912aaaca45fb65dd67c74e989722d6ae8717b6eff924eb684a13e")

# === Konfigurasi Umum ===
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_URL = os.getenv("API_URL", "http://10.125.139.7:8080")
GALLERY_ROOT = "output/galleries/gallery"
VIDEO_DIR = "videos/video_2"
MODEL_PATH = "model/yolo11n.pt"
PERSON_MODEL_PATH = 'model/finetune_pcb/model.pth.tar-30'
ESRGAN_URL = "https://tfhub.dev/captain-pool/esrgan-tf2/1"

# === Load Model Deteksi & Re-ID ===
yolo_model = YOLO(MODEL_PATH)
esrgan_model = hub.load(ESRGAN_URL)

person_model = torchreid.models.build_model(name='pcb_p6', num_classes=4, pretrained=True)
person_model.load_state_dict(torch.load(PERSON_MODEL_PATH, map_location=DEVICE)['state_dict'], strict=False)
person_model.to(DEVICE).eval()

vehicle_model = torchreid.models.build_model(name='resnet50', num_classes=1000, pretrained=True)
vehicle_model.to(DEVICE).eval()

transform_person = transforms.Compose([
  transforms.ToPILImage(), transforms.Resize((160, 64)),
  transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

transform_vehicle = transforms.Compose([
  transforms.ToPILImage(), transforms.Resize((256, 256)),
  transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# === Utilitas ===
def get_current_time(): return datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")

from datetime import datetime, timezone

def to_utc_z(dt_str):
    # Jika sudah ada 'Z', anggap sudah UTC
    if dt_str.endswith('Z'):
        return dt_str
    # Jika format tanpa zona, asumsikan local dan konversi ke UTC
    dt = datetime.fromisoformat(dt_str)
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

def preprocessing_sr(image):
  shape = tf.shape(image)
  height, width = shape[0] - (shape[0] % 4), shape[1] - (shape[1] % 4)
  cropped = tf.image.crop_to_bounding_box(image, 0, 0, height, width)
  return tf.expand_dims(cropped, 0)

def apply_sr(img_bgr):
  img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
  tensor = tf.convert_to_tensor(img_rgb, dtype=tf.float32)
  sr_img = esrgan_model(preprocessing_sr(tensor))
  sr_np = (tf.squeeze(sr_img).numpy() * 255).astype(np.uint8)
  return cv2.cvtColor(sr_np, cv2.COLOR_RGB2BGR)

def extract_vector(image, model, transform):
  img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
  input_tensor = transform(img_rgb).unsqueeze(0).to(DEVICE)
  flipped_tensor = transform(cv2.flip(img_rgb, 1)).unsqueeze(0).to(DEVICE)
  with torch.no_grad():
    vector = (model(input_tensor)[0] + model(flipped_tensor)[0]) / 2
  vector = vector.cpu().numpy()
  return (vector / np.linalg.norm(vector)).tolist()

def save_cropped_images(person_id, person_img, motor_img, gallery_path):
  person_dir = os.path.join(gallery_path, str(person_id), "person")
  motor_dir = os.path.join(gallery_path, str(person_id), "motor")
  os.makedirs(person_dir, exist_ok=True)
  os.makedirs(motor_dir, exist_ok=True)
  p_path = os.path.join(person_dir, f"person_{person_id}.jpg")
  m_path = os.path.join(motor_dir, f"motor_{person_id}.jpg")
  cv2.imwrite(p_path, person_img)
  cv2.imwrite(m_path, motor_img)
  return p_path, m_path

def is_motor_under_person(p_box, m_box, x_thresh=0.5):
  x1p, y1p, x2p, y2p = p_box
  x1m, y1m, x2m, y2m = m_box
  x_overlap = max(0, min(x2p, x2m) - max(x1p, x1m))
  return x_overlap / max(x2p - x1p, 1) > x_thresh and ((y1m + y2m) / 2) > ((y1p + y2p) / 2)

def save_to_json(data_entry, path):
  if os.path.exists(path):
    with open(path, 'r') as f:
      data = json.load(f)
  else:
    data = {}
  data.update(data_entry)
  with open(path, 'w') as f:
    json.dump(data, f, indent=2)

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
  gallery_path = os.path.join(GALLERY_ROOT, video_name)
  json_path = os.path.join(gallery_path, f"{video_name}_riders.json")
  os.makedirs(gallery_path, exist_ok=True)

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

          sr_crop_p = crop_p  # apply_sr(crop_p) if needed
          sr_crop_m = crop_m  # apply_sr(crop_m) if needed

          p_vec = extract_vector(sr_crop_p, person_model, transform_person)
          m_vec = extract_vector(sr_crop_m, vehicle_model, transform_vehicle)

          p_img_path, m_img_path = save_cropped_images(pid, sr_crop_p, sr_crop_m, gallery_path)

          data = {
            f"rider_{pid}": {
              "person_vector": p_vec,
              "motor_vector": m_vec,
              "time": timestamp_dict.get(video_name, get_current_time()),
              "location": video_name,
              "person_image": p_img_path,
              "motor_image": m_img_path
            }
          }

          save_to_json(data, json_path)
          seen_ids.add(pid)
          send_detection_to_api(BASE_URL, camera_id, sr_crop_p, sr_crop_m, video_name)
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
