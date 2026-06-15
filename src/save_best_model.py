import os
import random
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import numpy as np

# Set random seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(42)

# Load data paths
def load_and_split_data(dataset_dir='Dataset', seed=42):
    classes = sorted(os.listdir(dataset_dir))
    train_files = []
    val_files = []
    test_files = []
    
    for c in classes:
        class_dir = os.path.join(dataset_dir, c)
        files = sorted([f for f in os.listdir(class_dir) if f.endswith('.jpg')])
        random.Random(seed + int(c)).shuffle(files)
        
        train_files.extend([(os.path.join(class_dir, f), int(c)) for f in files[:6]])
        val_files.extend([(os.path.join(class_dir, f), int(c)) for f in files[6:8]])
        test_files.extend([(os.path.join(class_dir, f), int(c)) for f in files[8:10]])
        
    return train_files, val_files, test_files

train_files, val_files, test_files = load_and_split_data()

class DigitDataset(Dataset):
    def __init__(self, file_list, transform=None):
        self.file_list = file_list
        self.transform = transform
        
    def __len__(self):
        return len(self.file_list)
        
    def __getitem__(self, idx):
        img_path, label = self.file_list[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label

train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_dataset = DigitDataset(train_files, transform=train_transform)
val_dataset = DigitDataset(val_files, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

# Train ResNet18
print("Training ResNet18...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)

best_val_acc = 0.0
best_state = None

for epoch in range(25):
    model.train()
    for inputs, targets in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in val_loader:
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    val_acc = correct / total
    if val_acc >= best_val_acc:
        best_val_acc = val_acc
        best_state = copy.deepcopy(model.state_dict())

if best_state is not None:
    model.load_state_dict(best_state)

os.makedirs('outputs', exist_ok=True)
torch.save(model.state_dict(), 'outputs/best_model.pth')
print(f"Saved ResNet18 weights to outputs/best_model.pth. Val Acc: {best_val_acc:.4f}")

# Write predict.py
demo_code = """import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import sys
import os

def get_model():
    m = models.resnet18()
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m

def predict(img_path, weights_path='outputs/best_model.pth'):
    if not os.path.exists(img_path):
        print(f"Error: File {img_path} not found.")
        return
    
    # Load model
    model = get_model()
    model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    model.eval()
    
    # Load and preprocess image
    img = Image.open(img_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)[0].numpy()
        pred_label = np.argmax(probs)
        confidence = probs[pred_label]
        
    print(f"Image: {img_path}")
    print(f"Predicted Digit: {pred_label} (Confidence: {confidence:.2%})")
    print("Top 3 probabilities:")
    top_indices = np.argsort(probs)[::-1][:3]
    for i in top_indices:
        print(f"  Digit {i}: {probs[i]:.2%}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
    else:
        predict(sys.argv[1])
"""

with open('predict.py', 'w') as f:
    f.write(demo_code)
print("Created predict.py demo script in root.")
