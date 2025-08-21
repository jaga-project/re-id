import json
import numpy as np
import cv2
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Model
import os
import torchreid
import torch
from torchvision import transforms
import tensorflow_hub as hub
import tensorflow as tf
esrgan_model = hub.load("https://tfhub.dev/captain-pool/esrgan-tf2/1")

def preprocessing_sr(image):
    shape = tf.shape(image)
    height = shape[0] - (shape[0] % 4)
    width = shape[1] - (shape[1] % 4)
    cropped = tf.image.crop_to_bounding_box(image, 0, 0, height, width)
    return tf.expand_dims(cropped, 0)

def apply_sr(crop_img_bgr):
    
    img_tensor = tf.convert_to_tensor(crop_img_bgr, dtype=tf.float32)
    preprocessed = preprocessing_sr(img_tensor)
    sr_tensor = esrgan_model(preprocessed)
    sr_image = tf.squeeze(sr_tensor) / 255.0  
    sr_image_np = (sr_image.numpy() * 255).astype(np.uint8)  
    sr_image_bgr = cv2.cvtColor(sr_image_np, cv2.COLOR_RGB2BGR)
    return sr_image_bgr

torchreid.models.show_avai_models()  

person_model = torchreid.models.build_model(
  name='pcb_p6',  
  num_classes=4, 
  pretrained=True
)

checkpoint = torch.load(
    'log/finetune_pcb/model/model.pth.tar-30',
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

os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = '/usr/lib/qt/plugins'  
os.environ['QT_QPA_PLATFORM'] = 'xcb'
base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
feature_extractor = Model(inputs=base_model.input, outputs=base_model.output)

def load_database(json_path):
  with open(json_path, 'r') as f:
    data = json.load(f)
  return data

def extract_person_vector(image):
  if isinstance(image, str):
    image = cv2.imread(image)


  image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
  is_apply_sr = False
  if is_apply_sr:
    image = apply_sr(image)

  input_tensor = transform_person(image).unsqueeze(0)
  flipped_image = cv2.flip(image, 1) 
  flipped_tensor = transform_person(flipped_image).unsqueeze(0)

  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  input_tensor = input_tensor.to(device)
  flipped_tensor = flipped_tensor.to(device)

  with torch.no_grad():
    features = person_model(input_tensor)
    flipped_features = person_model(flipped_tensor)

  vector = (features[0] + flipped_features[0]) / 2
  vector = vector.cpu().numpy()
  vector = vector / np.linalg.norm(vector)

  return vector.tolist()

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

def extract_motor_vector(image):
    if isinstance(image, str):
        image = cv2.imread(image)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    input_tensor = transform_vehicle(image).unsqueeze(0)
    flipped_image = cv2.flip(image, 1)
    flipped_tensor = transform_vehicle(flipped_image).unsqueeze(0)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    input_tensor = input_tensor.to(device)
    flipped_tensor = flipped_tensor.to(device)

    with torch.no_grad():
        features = vehicle_model(input_tensor)
        flipped_features = vehicle_model(flipped_tensor)

    vector = (features[0] + flipped_features[0]) / 2
    vector = vector.cpu().numpy()
    vector = vector / np.linalg.norm(vector)

    return vector.tolist()

def match_query(query_vector, database, target='person'):
  query_vector = np.array(query_vector).reshape(1, -1)  

  scores = []
  for rider_id, entry in database.items():
    db_vector = np.array(entry[f'{target}_vector']).reshape(1, -1)  
    score = cosine_similarity(query_vector, db_vector)[0][0] 
    scores.append((rider_id, score))  
  return scores

def calculate_final_scores(person_scores, motor_scores):
  final_scores = {}
  for (pid, p_score), (mid, m_score) in zip(person_scores, motor_scores):
    assert pid == mid, "Mismatch id between person and motor!"

    if p_score > 0.1 and m_score > 0.1:
      final = (p_score + m_score) / 2
    elif m_score > 0.1:
      final = 0.8 * m_score
    elif p_score > 0.1:
      final = 0.6 * p_score
    else:
      final = 0
    final_scores[pid] = final
  return final_scores

def visualize_ranking(person_scores, motor_scores, final_scores, database, output_json="ranking_results.json"):
  sorted_scores = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
  sorted_person_scores = sorted(person_scores, key=lambda x: x[1], reverse=True)
  sorted_motor_scores = sorted(motor_scores, key=lambda x: x[1], reverse=True)

  
  print("=== Top Matching Results ===")
  ranking_data = []
  for idx, (rider_id, score) in enumerate(sorted_scores):
    rider_info = database[rider_id]  
    print(f"Rank {idx+1}: Rider ID {rider_id} | Score: {score:.4f} | Time: {rider_info['time']} | Location: {rider_info['location']}")
    
    ranking_data.append({
      "rider_id": rider_id,
      "person_scores": round(sorted_person_scores[idx][1], 4),
      "motor_scores": round(sorted_motor_scores[idx][1], 4),
      "score": round(score, 4),
      "rank": idx + 1
    })
  
  with open(output_json, 'w') as f:
    json.dump(ranking_data, f, indent=2)
  
  riders = [f"Rider {entry['rider_id']}" for entry in ranking_data]
  scores = [entry['score'] for entry in ranking_data]
  
  plt.figure(figsize=(10,5))
  plt.bar(riders, scores, color='skyblue')
  plt.xlabel("Riders")
  plt.ylabel("Final Score")
  plt.title("Rider Matching Ranking")
  plt.xticks(rotation=45)
  plt.tight_layout()
  plt.show()


import os

def main():
  gallery_root = "gallery"
  query_person = extract_person_vector("person.png")
  query_motor = extract_motor_vector("motor.png")

  for cam_folder in os.listdir(gallery_root):
    cam_path = os.path.join(gallery_root, cam_folder)
    if not os.path.isdir(cam_path):
      continue

    json_path = os.path.join(cam_path, f"{cam_folder}_riders.json")
    if not os.path.isfile(json_path):
      print(f"Skipping {cam_folder}: JSON file not found.")
      continue

    print(f"\n=== Processing {cam_folder} ===")
    database = load_database(json_path)

    person_scores = match_query(query_person, database, target='person')
    motor_scores = match_query(query_motor, database, target='motor')

    final_scores = calculate_final_scores(person_scores, motor_scores)

    output_json = os.path.join(cam_path, f"results_{cam_folder}.json")
    visualize_ranking(person_scores, motor_scores, final_scores, database, output_json=output_json)


if __name__ == "__main__":
  main()
