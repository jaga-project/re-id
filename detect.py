import os
import cv2
from PIL import Image
from ultralytics import YOLO

# Load model YOLO (pastikan sudah install ultralytics: pip install ultralytics)
model = YOLO('yolov8n.pt')  # Ganti dengan model YOLO yang Anda punya

CLASS_MOTOR = 3   # motorcycle (cek sesuai model YOLO Anda)
CLASS_PERSON = 0  # person

input_videos = 'videos_3'
output_motor = 'dataset_2/motor'
output_person = 'dataset_2/orang'

os.makedirs(output_motor, exist_ok=True)
os.makedirs(output_person, exist_ok=True)

for video_name in os.listdir(input_videos):
    video_path = os.path.join(input_videos, video_name)
    if not video_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        continue

    cap = cv2.VideoCapture(video_path)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame to PIL Image
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        # Deteksi objek
        results = model(img)

        for i, det in enumerate(results[0].boxes):
            cls = int(det.cls)
            xyxy = det.xyxy[0].cpu().numpy().astype(int)
            crop = img.crop((xyxy[0], xyxy[1], xyxy[2], xyxy[3]))
            
            w, h = crop.size
            if w * h < 300:
              continue

            if cls == CLASS_MOTOR:
                save_path = os.path.join(
                    output_motor, f"{os.path.splitext(video_name)[0]}_f{frame_idx}_motor_{i}.jpg"
                )
                crop.save(save_path)
            elif cls == CLASS_PERSON:
                save_path = os.path.join(
                    output_person, f"{os.path.splitext(video_name)[0]}_f{frame_idx}_person_{i}.jpg"
                )
                crop.save(save_path)

        frame_idx += 1

    cap.release()

print("Selesai deteksi dan crop dari semua video.")