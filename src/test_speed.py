import time
import torch
import torch.nn as nn
from torchvision import models

# Test ResNet18 on 64x64 input
x = torch.randn(8, 3, 64, 64)
model = models.resnet18()
model.fc = nn.Linear(model.fc.in_features, 10)

start = time.time()
out = model(x)
loss = out.sum()
loss.backward()
duration = time.time() - start
print(f"Forward + Backward pass for 1 batch of size 8 (64x64) took: {duration:.4f} seconds")

# Test ResNet18 on 224x224 input
x_large = torch.randn(8, 3, 224, 224)
start = time.time()
out_large = model(x_large)
loss_large = out_large.sum()
loss_large.backward()
duration_large = time.time() - start
print(f"Forward + Backward pass for 1 batch of size 8 (224x224) took: {duration_large:.4f} seconds")
