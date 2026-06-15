import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models

torch.set_num_threads(2)


def predict(img_path, weights_path="outputs/mobilenetv2.pth"):
    if not os.path.exists(img_path):
        print(f"Error: File {img_path} not found.")
        return

    # Load MobileNetV2 model
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()

    # Load and preprocess image
    img = Image.open(img_path).convert("RGB").resize((64, 64))
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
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


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
    else:
        predict(sys.argv[1])
