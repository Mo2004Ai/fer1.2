from config import device
from dataset import FERDatasetAligned, train_transform, val_transform
from config import train_dir, val_dir
from model import emotion
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter
import numpy as np
import torch.optim as optim

# Datasets
train_dataset = FERDatasetAligned(train_dir, transform=train_transform)
val_dataset = FERDatasetAligned(val_dir, transform=val_transform)

# Weighted sampler
targets = [label for _, label in train_dataset.samples]
class_counts = Counter(targets)
counts_arr = np.array([class_counts[i] for i in range(len(class_counts))], dtype=np.float32)
total_samples = float(sum(counts_arr))
class_weights = total_samples / counts_arr
sample_weights = [class_weights[label] for label in targets]
sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights),
                                num_samples=len(sample_weights),
                                replacement=True)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=128, sampler=sampler,
                          num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False,
                        num_workers=0, pin_memory=True)

# Model
num_classes = len(train_dataset.classes)
model = emotion(num_classes=num_classes).to(device)

# Optimizer & Loss
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
