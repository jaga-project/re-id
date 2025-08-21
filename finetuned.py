import torchreid
import torch
import os

import torchreid
import os

# Path dataset
root = 'dataset'
train_dir = os.path.join(root, 'train')
query_dir = os.path.join(root, 'query')
gallery_dir = os.path.join(root, 'gallery')

# Fungsi bantu untuk membaca data dari direktori
def process_dir(dir_path, camid=0):
  data = []
  pid_container = sorted(os.listdir(dir_path))
  for pid, person_dir in enumerate(pid_container):
    person_path = os.path.join(dir_path, person_dir)
    for fname in os.listdir(person_path):
      if fname.endswith(('.jpg', '.png')):
        fpath = os.path.join(person_path, fname)
        data.append((fpath, pid, camid))
  return data

# Custom dataset dalam bentuk class turunan dari torchreid.data.ImageDataset
from torchreid.data.datasets import ImageDataset

class NewDataset(ImageDataset):
  dataset_dir = root

  def __init__(self, root='', **kwargs):
    train = process_dir(train_dir)
    query = process_dir(query_dir, camid=1)
    gallery = process_dir(gallery_dir)
    print(query)
    print(gallery)
    super().__init__(train, query, gallery, **kwargs)

def main():
  # Registrasi dataset ke torchreid
  torchreid.data.register_image_dataset('new_dataset', NewDataset)


  # 2. Build DataManager manual
  datamanager = torchreid.data.ImageDataManager(
      root=root,
      sources='new_dataset',  # Pilih salah satu, hanya untuk placeholder
      height=160,
      width=64,
      batch_size_train=32,
      batch_size_test=100,
  )

  # 3. Build model, optimizer, scheduler, engine seperti sebelumnya
  model_name = 'pcb_p6'
  num_classes = len(os.listdir(train_dir))  # Jumlah identitas di train
  model = torchreid.models.build_model(
      name=model_name,
      num_classes=num_classes,
      loss='softmax'
  )
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  model = model.to(device)

  optimizer = torchreid.optim.build_optimizer(
      model, optim='adam', lr=0.0003
  )
  scheduler = torchreid.optim.build_lr_scheduler(
      optimizer, lr_scheduler='single_step', stepsize=20
  )

  engine = torchreid.engine.ImageSoftmaxEngine(
      datamanager, model, optimizer, scheduler, label_smooth=True
  )

  engine.run(
      save_dir='log/finetune_pcb',
      max_epoch=60,
      eval_freq=10,
      print_freq=10,
      test_only=False
  )
  
if __name__ == '__main__':
  main()