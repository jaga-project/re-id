import requests
import time
import json
import os
from datetime import datetime, timedelta
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch
from torchvision import transforms
import torchreid
import logging
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

key = os.getenv("API_KEY", "jagaprotel2025")
BASE_URL = os.getenv("API_URL", "http://10.125.139.7:8080")

person_model = torchreid.models.build_model(
  name='pcb_p6',  
  num_classes=4, 
  pretrained=True
)

checkpoint = torch.load(
    'model/finetune_pcb/model.pth.tar-30',
    map_location='cuda' if torch.cuda.is_available() else 'cpu',
    weights_only=False
)
person_model.load_state_dict(checkpoint['state_dict'], strict=False)

person_model.eval()
person_model.to('cuda' if torch.cuda.is_available() else 'cpu')

transform_person = transforms.Compose([
  transforms.ToPILImage(),
  transforms.Resize((160, 64)),
  transforms.ToTensor(),
  transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

vehicle_model = torchreid.models.build_model(
    name='resnet50',
    num_classes=1000,
    pretrained=True
)
vehicle_model.eval()
vehicle_model.to('cuda' if torch.cuda.is_available() else 'cpu')

transform_vehicle = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def extract_person_vector(image):
  if isinstance(image, str):
    image = cv2.imread(image)

  image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

  input_tensor = transform_person(image).unsqueeze(0)
  flipped_image = cv2.flip(image, 1)  
  flipped_tensor = transform_person(flipped_image).unsqueeze(0)

  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  input_tensor = input_tensor.to(device)
  flipped_tensor = flipped_tensor.to(device)

  with torch.no_grad():
    try:
      features = person_model(input_tensor)
    except Exception as e:
      print("Error:", e)
    flipped_features = person_model(flipped_tensor)
  # Average kedua fitur
  vector = (features[0] + flipped_features[0]) / 2
  vector = vector.cpu().numpy()
  vector = vector / np.linalg.norm(vector)
  return vector.tolist()

def extract_motor_vector(image):
    if isinstance(image, str):
        image = cv2.imread(image)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Versi asli
    input_tensor = transform_vehicle(image).unsqueeze(0)
    # Versi flipped horizontal
    flipped_image = cv2.flip(image, 1)
    flipped_tensor = transform_vehicle(flipped_image).unsqueeze(0)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    input_tensor = input_tensor.to(device)
    flipped_tensor = flipped_tensor.to(device)

    with torch.no_grad():
        features = vehicle_model(input_tensor)
        flipped_features = vehicle_model(flipped_tensor)

    # Average kedua fitur
    vector = (features[0] + flipped_features[0]) / 2
    vector = vector.cpu().numpy()
    vector = vector / np.linalg.norm(vector)

    return vector.tolist()

# BELUMA_DIPROSES, SEDANG_DIPROSES, SUDAH_DITEMUKAN
def update_lost_report_status(base_url, lost_id, status="SUDAH_DITEMUKAN"):
    url = f"{base_url}/api/lost_reports/{lost_id}"
    headers = {
        "X-API-Key": key,
        "Content-Type": "application/json"
    }
    payload = {
        "status": status
    }
    response = requests.put(url, headers=headers, json=payload)
    if response.status_code in (200, 204):
        print(f"Lost report {lost_id} status updated to {status}.")
        return True
    else:
        print(f"Failed to update lost report {lost_id}. Status code: {response.status_code}, Response: {response.text}")
        return False
  
def fetch_camera_by_id(base_url, camera_id):
    url = f"{base_url}/api/cameras/{camera_id}"
    headers = {
        "X-API-Key": key,
    }
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Failed to fetch camera {camera_id}. Status code: {response.status_code}")
        return None

def match_query(query_vector, database, target='person'):
    query_vector = np.array(query_vector).reshape(1, -1)
    scores = []
    for entry in database:
        db_vector = np.array(entry[f'{target}_vector']).reshape(1, -1)
        score = cosine_similarity(query_vector, db_vector)[0][0]

        scores.append((entry['id'], score))
    return scores

def calculate_final_scores(person_scores, motor_scores):
  final_scores = {}
  if len(person_scores) != 0 and len(motor_scores) != 0:
    for (pid, p_score), (mid, m_score) in zip(person_scores, motor_scores):
      assert pid == mid, "Mismatch id between person and motor!"

      if p_score > 0.1 and m_score > 0.1:
        final = (p_score*0.7 + m_score*0.3)
      elif m_score > 0.1:
        final = 0.8 * m_score
      elif p_score > 0.1:
        final = 0.6 * p_score
      else:
        final = 0
      final_scores[pid] = final
  elif len(person_scores) != 0:
    for pid, p_score in person_scores:
      if p_score > 0.1:
        final_scores[pid] = 0.6 * p_score
  elif len(motor_scores) != 0:
    for mid, m_score in motor_scores:
      if m_score > 0.1:
        final_scores[mid] = 0.8 * m_score
        
  return final_scores

def fetch_lost_reports(base_url):
    url = f"{base_url}/api/lost_reports?status=BELUM_DIPROSES"
    headers = {
        "X-API-Key": key,
    }
    response = requests.get(url, headers=headers)
 
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Failed to fetch lost reports. Status code: {response.status_code}")
        return []

def fetch_detected_data(base_url, start_time, end_time, latitude=None, longitude=None, radius=1):
    url = f"{base_url}/api/detected?start_time={start_time}&end_time={end_time}"
    if latitude is not None and longitude is not None:
        url += f"&lat={latitude}&lon={longitude}&radius_km={radius}"
    print(f"Fetching detected data from {url}")
    headers = {
        "X-API-Key": key
    }
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        return response.json()
    else:
        print(f"Failed to fetch detected data. Status code: {response.status_code}")
        return []
      
def post_suspect(base_url, suspects):
    """
    suspects: list of dict, each dict:
    {
        "detected_id": ...,
        "lost_id": ...,
        "person_score": ...,
        "motor_score": ...,
        "final_score": ...
    }
    """
    url = f"{base_url}/api/suspects/batch"
    headers = {
        "X-API-Key": key,
        "Content-Type": "application/json"
    }
    response = requests.post(url, headers=headers, json=suspects)
    if response.status_code in (200, 201):
        print(f"Suspects posted: {suspects}")
        return response.json()
    else:
        print(f"Failed to post suspects. Status code: {response.status_code}, Response: {response.text}")
        return None

def download_image(base_url, image_url):
    if image_url.startswith('/'):
        url = base_url.rstrip('/') + image_url
    else:
        url = image_url
    resp = requests.get(url)
    if resp.status_code == 200:
        img_array = np.frombuffer(resp.content, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        return img
    else:
        print(f"Failed to download image: {url}")
        return None

def to_utc_z(dt):
  return dt.isoformat() + "Z"

def increase_time_scope(end_time_str, num_try):
  dt = datetime.strptime(end_time_str, "%Y-%m-%dT%H:%M:%SZ")
  increment = timedelta(minutes=1, seconds=30)
  if num_try % 10 == 0:
    increment += timedelta(hours=1)
  return to_utc_z(dt + increment)

def extract_query_vectors(base_url, report):
    person_url = report.get('person_evidence_image_url')
    motor_url = report.get('motor_evidence_image_url')
    person = extract_person_vector(download_image(base_url, person_url)) if person_url else None
    motor = extract_motor_vector(download_image(base_url, motor_url)) if motor_url else None
    return person, motor

def build_vector_database(base_url, detected_data):
  database = []
  for d in detected_data:

    person_img = download_image(base_url, d['person_image_url'])
    motor_img = download_image(base_url, d['motorcycle_image_url'])
    
    if person_img is None or motor_img is None:
      continue
    
    database.append({
      'id': d['detected_id'],
      'person_vector': extract_person_vector(person_img),
      'motor_vector': extract_motor_vector(motor_img),
      'person_image_url': base_url + d['person_image_url'],
      'motor_image_url': base_url + d['motorcycle_image_url'],
      'camera_id': d['camera_id'],
      'timestamp': d['timestamp'],
    })
  return database

def get_scores(query_person, query_motor, database):
  if query_person:
    person_scores = match_query(query_person, database, target='person')
  else:
    person_scores = []

  if query_motor:
    motor_scores = match_query(query_motor, database, target='motor')
  else:
    motor_scores = []

  final_scores = calculate_final_scores(person_scores, motor_scores)
  return person_scores, motor_scores, final_scores

def filter_valid_matches(database, person_scores, motor_scores, final_scores, all_matches, min_scores=0.61):
  biggest_score = {}
  for entry in database:
    if entry['camera_id'] in [m['camera_id'] for m in all_matches]:
      continue
    det_id = entry['id']
    f_score = final_scores.get(det_id, 0)
    
    if f_score < min_scores:
      continue
    
    p_score = next((s for i, s in person_scores if i == det_id), None)
    m_score = next((s for i, s in motor_scores if i == det_id), None)
  
    if biggest_score and biggest_score['final_scores'] < f_score:
      filtered_entry = {k: v for k, v in entry.items() if k not in ('person_vector', 'motor_vector')}
      biggest_score = {**filtered_entry, 'person_scores': p_score, 'motor_scores': m_score, 'final_scores': f_score}
    elif not biggest_score:
      filtered_entry = {k: v for k, v in entry.items() if k not in ('person_vector', 'motor_vector')}
      biggest_score = {**filtered_entry, 'person_scores': p_score, 'motor_scores': m_score, 'final_scores': f_score}
      
  return biggest_score

# ====== Main Matching Process ======
def process_matching(base_url, lost_reports):
  for report in lost_reports:
    update_lost_report_status(base_url, report['lost_id'], status="SEDANG_DIPROSES")
    logger.info(f"Processing lost report ID: {report['lost_id']}")
    
    lost_time = datetime.strptime(report['timestamp'], "%Y-%m-%dT%H:%M:%SZ")
    start_time = to_utc_z(lost_time)
    end_time = to_utc_z(lost_time + timedelta(minutes=1, seconds=30))
    
    latitude = report.get('latitude', 0.0)
    longitude = report.get('longitude', 0.0)
    radius = 1
    num_try = 0
    all_matches = []

    query_person, query_motor = extract_query_vectors(base_url, report)

    while True:
      logger.info(f"Checking time window: {start_time} to {end_time} | Radius: {radius}km")
      detected_data = fetch_detected_data(base_url, start_time, end_time, latitude, longitude, radius)

      database = build_vector_database(base_url, detected_data)
      person_scores, motor_scores, final_scores = get_scores(query_person, query_motor, database)
      valid_matches = filter_valid_matches(database, person_scores, motor_scores, final_scores, all_matches)

      if not valid_matches:
        num_try += 1
        radius += 1
        if num_try >= 100:
          logger.warning(f"Failed to match report ID: {report['lost_id']} after {num_try} tries.")
          break
        end_time = increase_time_scope(end_time, num_try)
        continue
      else:
        num_try = 0
        radius = 1

      all_matches.append(valid_matches)
      
      camera = fetch_camera_by_id(base_url, valid_matches['camera_id'])
      if not camera:
        continue
      latitude = camera.get('latitude', 0.0)
      longitude = camera.get('longitude', 0.0)
      last_match_time = datetime.strptime(valid_matches['timestamp'], "%Y-%m-%dT%H:%M:%SZ")
      start_time = to_utc_z(last_match_time)
      end_time = to_utc_z(last_match_time + timedelta(minutes=1, seconds=30))

    # Save result
    with open(f"hasil_matching_{report['lost_id']}.json", "w") as f:
      json.dump(all_matches, f, indent=2)
    logger.info(f"Saved results to hasil_matching_{report['lost_id']}.json")
    
    payload = [{
      "lost_id": report['lost_id'],
      "detected_id": m['id'],
      "person_score": m['person_scores'],
      "motor_score": m['motor_scores'],
      "final_score": m['final_scores']
    } for m in all_matches]
    
    if payload:
      update_lost_report_status(base_url, report['lost_id'], status="SUDAH_DITEMUKAN")
      post_suspect(base_url, payload)
      break


def main():
    base_url = BASE_URL

    while True:
        # print("loop")

        lost_reports = fetch_lost_reports(base_url)
        # print(f"lost reports.")

        if lost_reports:
            print(f"Found {len(lost_reports)} new lost reports.")
            process_matching(base_url, lost_reports)
        else:
            print("No new lost reports.")
        time.sleep(300) 

if __name__ == "__main__":
    main()