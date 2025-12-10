import torch
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data_root = r"C:\Users\Muhammed\Desktop\fem\fem\kagglehub\datasets\shuvoalok\raf-db-dataset\versions\archive"
train_dir = os.path.join(data_root,"train")
val_dir = os.path.join(data_root, "test")


