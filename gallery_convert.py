import os
import shutil

src_gallery = 'gallery'      # Folder asal
dst_dataset = 'dataset'      # Folder tujuan

# Pastikan folder tujuan ada
os.makedirs(os.path.join(dst_dataset, 'motor'), exist_ok=True)
os.makedirs(os.path.join(dst_dataset, 'person'), exist_ok=True)

for cam_name in os.listdir(src_gallery):
    cam_path = os.path.join(src_gallery, cam_name)
    if not os.path.isdir(cam_path):
        continue

    for person_id in os.listdir(cam_path):
        id_path = os.path.join(cam_path, person_id)
        if not os.path.isdir(id_path):
            continue

        for obj_type in ['motor', 'person']:
            obj_path = os.path.join(id_path, obj_type)
            if not os.path.isdir(obj_path):
                continue

            dst_obj_dir = os.path.join(dst_dataset, obj_type)
            for img_name in os.listdir(obj_path):
                src_img = os.path.join(obj_path, img_name)
                if not os.path.isfile(src_img):
                    continue
                # Nama file baru agar unik: cam_personid_namafile
                dst_img = os.path.join(dst_obj_dir, f"{cam_name}_{person_id}_{img_name}")
                shutil.copy2(src_img, dst_img)

print("Selesai copy ke struktur dataset/motor/ dan dataset/person/")