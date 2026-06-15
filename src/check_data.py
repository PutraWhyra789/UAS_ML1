import os
import numpy as np
from PIL import Image

dataset_dir = 'Dataset'
classes = sorted(os.listdir(dataset_dir))

print("Class sizes and image properties:")
for c in classes:
    class_dir = os.path.join(dataset_dir, c)
    files = os.listdir(class_dir)
    print(f"Class {c}: {len(files)} files")
    for file in files[:1]:
        img_path = os.path.join(class_dir, file)
        with Image.open(img_path) as img:
            arr = np.array(img)
            print(f"  {file} - Format: {img.format}, Size: {img.size}, Mode: {img.mode}")
            print(f"    Min value: {arr.min()}, Max value: {arr.max()}, Mean: {arr.mean():.2f}")
