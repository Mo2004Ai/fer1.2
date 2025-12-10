import os
from PIL import Image
import cv2
from torch.utils.data import Dataset
from torchvision import transforms

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def align_face(img_path, size=(48,48)):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        face = cv2.resize(gray, size)
    else:
        x, y, w, h = faces[0]
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, size)
    return Image.fromarray(face)

train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.RandomCrop(48, padding=4),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

class FERDatasetAligned(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform
        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir,d))])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        for cls in self.classes:
            cls_path = os.path.join(root_dir, cls)
            for img_name in os.listdir(cls_path):
                self.samples.append((os.path.join(cls_path, img_name), self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = align_face(img_path)
        if self.transform:
            img = self.transform(img)
        return img, label
 
# لتجنب مشاكل import، إنشاء الـ datasets والـ loaders يكون جوه main
if __name__ == "__main__":
    from config import train_dir, val_dir
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from collections import Counter
    import numpy as np

    train_dataset = FERDatasetAligned(train_dir, transform=train_transform)
    val_dataset = FERDatasetAligned(val_dir, transform=val_transform)

    targets = [label for _, label in train_dataset.samples]
    class_counts = Counter(targets)
    counts_arr = np.array([class_counts[i] for i in range(len(class_counts))], dtype=np.float32)
    total_samples = float(sum(counts_arr))
    class_weights = total_samples / counts_arr
    sample_weights = [class_weights[label] for label in targets]
    sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights),
                                    num_samples=len(sample_weights),
                                    replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=128, sampler=sampler,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False,
                            num_workers=0, pin_memory=True)
