import os
import random
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import pandas as pd
from lime import lime_image
from skimage.segmentation import mark_boundaries

# Set random seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed(42)

# Limit CPU threads
torch.set_num_threads(2)
torch.set_num_interop_threads(2)

os.makedirs('outputs', exist_ok=True)

# 1. Load All Images
def load_all_images(dataset_dir='Dataset'):
    classes = sorted(os.listdir(dataset_dir))
    all_data = []
    for c in classes:
        class_dir = os.path.join(dataset_dir, c)
        files = sorted([f for f in os.listdir(class_dir) if f.endswith('.jpg')])
        for f in files:
            img_path = os.path.join(class_dir, f)
            img = Image.open(img_path).convert('RGB').resize((64, 64))
            all_data.append((img, int(c)))
    return all_data

all_data = load_all_images()

# 2. Augmentation function
def augment_data_list(pil_list, num_aug=9, seed=42):
    augmented_list = []
    random.seed(seed)
    aug_transform = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.RandomAffine(0, translate=(0.08, 0.08), scale=(0.92, 1.08)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
    ])
    for img, label in pil_list:
        augmented_list.append((img, label))
        for _ in range(num_aug):
            augmented_list.append((aug_transform(img), label))
    return augmented_list

class DigitDataset(Dataset):
    def __init__(self, pil_list, transform=None):
        self.pil_list = pil_list
        self.transform = transform
    def __len__(self):
        return len(self.pil_list)
    def __getitem__(self, idx):
        img, label = self.pil_list[idx]
        if self.transform:
            img = self.transform(img)
        return img, label

dl_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_ml_features(pil_list):
    X = []
    y = []
    for img, label in pil_list:
        img_gray = img.convert('L')
        X.append(np.array(img_gray, dtype=np.float32).flatten() / 255.0)
        y.append(label)
    return np.array(X), np.array(y)

# Model architectures
class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CustomCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

def train_dl_model(model, train_loader, epochs=5, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
    return model

print("Augmenting all 100 images...")
all_data_augmented = augment_data_list(all_data)
train_dataset = DigitDataset(all_data_augmented, transform=dl_transform)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

torch_model_names = ["Custom CNN", "ResNet18", "MobileNetV2"]
comparison_path = "outputs/model_comparison.csv"
if os.path.exists(comparison_path):
    df_summary = pd.read_csv(comparison_path)
    best_overall_row = df_summary.sort_values(
        ["Mean Accuracy", "Aggregated F1-Score"], ascending=False
    ).iloc[0]
    best_torch_row = df_summary[df_summary["Model"].isin(torch_model_names)].sort_values(
        ["Mean Accuracy", "Aggregated F1-Score"], ascending=False
    ).iloc[0]
    best_torch_model_name = best_torch_row["Model"]
else:
    print("outputs/model_comparison.csv not found. Falling back to MobileNetV2 for best_model.pth.")
    best_overall_row = None
    best_torch_row = None
    best_torch_model_name = "MobileNetV2"

print(f"Best PyTorch model for outputs/best_model.pth: {best_torch_model_name}")
trained_torch_models = {}

# Train production Custom CNN
print("Training Custom CNN...")
final_model = CustomCNN()
final_model = train_dl_model(final_model, train_loader, epochs=6, lr=1e-3)
trained_torch_models["Custom CNN"] = final_model
torch.save(final_model.state_dict(), "outputs/custom_cnn.pth")
print("Saved Custom CNN weights to outputs/custom_cnn.pth")

# Train production ResNet18
print("Training ResNet18...")
final_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
final_resnet.fc = nn.Linear(final_resnet.fc.in_features, 10)
final_resnet = train_dl_model(final_resnet, train_loader, epochs=5, lr=5e-4)
trained_torch_models["ResNet18"] = final_resnet
torch.save(final_resnet.state_dict(), "outputs/resnet18.pth")
print("Saved ResNet18 weights to outputs/resnet18.pth")

# Train production MobileNetV2 and save with an explicit model name
print("Training MobileNetV2...")
final_mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
final_mobilenet.classifier[1] = nn.Linear(final_mobilenet.classifier[1].in_features, 10)
final_mobilenet = train_dl_model(final_mobilenet, train_loader, epochs=5, lr=5e-4)
trained_torch_models["MobileNetV2"] = final_mobilenet
torch.save(final_mobilenet.state_dict(), "outputs/mobilenetv2.pth")
print("Saved MobileNetV2 weights to outputs/mobilenetv2.pth")

best_final_model = trained_torch_models[best_torch_model_name]
torch.save(best_final_model.state_dict(), "outputs/best_model.pth")
best_model_info = {
    "selected_model": best_torch_model_name,
    "selection_metric": "Mean Accuracy",
    "selection_source": comparison_path if os.path.exists(comparison_path) else "fallback",
    "saved_path": "outputs/best_model.pth",
}
if best_torch_row is not None:
    best_model_info.update(
        {
            "mean_accuracy": float(best_torch_row["Mean Accuracy"]),
            "std_dev": float(best_torch_row["Std Dev"]),
            "aggregated_f1_score": float(best_torch_row["Aggregated F1-Score"]),
            "overall_best_model": best_overall_row["Model"],
            "overall_best_mean_accuracy": float(best_overall_row["Mean Accuracy"]),
        }
    )
with open("outputs/best_model_info.json", "w", encoding="utf-8") as f:
    json.dump(best_model_info, f, indent=2)
print(
    f"Saved TRUE best PyTorch model ({best_torch_model_name}) "
    "to outputs/best_model.pth"
)

# Train production SVM
print("Training SVM...")
X_train_final, y_train_final = get_ml_features(all_data_augmented)
final_svm = SVC(kernel='linear', C=1.0, probability=True, random_state=42)
final_svm.fit(X_train_final, y_train_final)

# Hook-based Grad-CAM
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.features = None
        self.forward_hook = target_layer.register_forward_hook(self.save_features)
        self.backward_hook = target_layer.register_full_backward_hook(self.save_gradients)
    def save_features(self, module, input, output):
        self.features = output
    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
    def generate_heatmap(self, input_tensor, class_idx):
        self.model.eval()
        output = self.model(input_tensor)
        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()
        gradients = self.gradients.cpu().data.numpy()[0]
        features = self.features.cpu().data.numpy()[0]
        weights = np.mean(gradients, axis=(1, 2))
        heatmap = np.zeros(features.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            heatmap += w * features[i]
        heatmap = np.maximum(heatmap, 0)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        self.forward_hook.remove()
        self.backward_hook.remove()
        return heatmap

# Sample image
sample_img, sample_label = all_data[0] # digit 0
input_tensor = dl_transform(sample_img).unsqueeze(0)
img_np = np.array(sample_img) / 255.0

print("Generating Grad-CAM for Custom CNN...")
target_layer_cnn = final_model.features[-2]
grad_cam_cnn = GradCAM(final_model, target_layer_cnn)
heatmap_cnn = grad_cam_cnn.generate_heatmap(input_tensor, sample_label)

print("Generating Grad-CAM for ResNet18...")
target_layer_res = final_resnet.layer4[-1].conv2
grad_cam_res = GradCAM(final_resnet, target_layer_res)
heatmap_res = grad_cam_res.generate_heatmap(input_tensor, sample_label)

print("Generating Grad-CAM for MobileNetV2...")
target_layer_mb = final_mobilenet.features[-1][0]
grad_cam_mb = GradCAM(final_mobilenet, target_layer_mb)
heatmap_mb = grad_cam_mb.generate_heatmap(input_tensor, sample_label)

def get_superimposed(heatmap, img_np):
    heatmap_resized = np.array(Image.fromarray((heatmap * 255).astype(np.uint8)).resize((64, 64))) / 255.0
    heatmap_colored = plt.cm.jet(heatmap_resized)[:, :, :3]
    superimposed = heatmap_colored * 0.4 + img_np * 0.6
    superimposed = superimposed / superimposed.max()
    return superimposed

superimposed_cnn = get_superimposed(heatmap_cnn, img_np)
superimposed_res = get_superimposed(heatmap_res, img_np)
superimposed_mb = get_superimposed(heatmap_mb, img_np)

print("Saving Grad-CAM comparison...")
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
axes[0].imshow(img_np)
axes[0].set_title("Original Image (64x64)", fontsize=12, fontweight="bold")
axes[0].axis("off")

axes[1].imshow(superimposed_cnn)
axes[1].set_title("Grad-CAM Custom CNN\n(Trained from Scratch)", fontsize=11, fontweight="bold")
axes[1].axis("off")

axes[2].imshow(superimposed_res)
axes[2].set_title("Grad-CAM ResNet18\n(Transfer Learning)", fontsize=11, fontweight="bold")
axes[2].axis("off")

axes[3].imshow(superimposed_mb)
axes[3].set_title("Grad-CAM MobileNetV2\n(Transfer Learning)", fontsize=11, fontweight="bold")
axes[3].axis("off")

plt.tight_layout()
plt.savefig("outputs/gradcam_resnet18_digit.png", dpi=150)
plt.close()

# Explain LIME
print("Running LIME explanation comparison...")
explainer = lime_image.LimeImageExplainer(random_state=42)

def predict_fn(images):
    final_model.eval()
    tensors = []
    for img in images:
        pil_img = Image.fromarray((img * 255).astype(np.uint8))
        tensor = dl_transform(pil_img)
        tensors.append(tensor)
    batch = torch.stack(tensors)
    with torch.no_grad():
        outputs = final_model(batch)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
    return probs

def predict_fn_svm(images):
    X_perturbed = []
    for img in images:
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        X_perturbed.append(gray.flatten())
    probs = final_svm.predict_proba(X_perturbed)
    return probs

print("Running LIME on SVM...")
explanation_svm = explainer.explain_instance(
    img_np.astype(np.float64), predict_fn_svm, top_labels=5, hide_color=0, num_samples=30
)
temp_svm, mask_svm = explanation_svm.get_image_and_mask(
    explanation_svm.top_labels[0], positive_only=True, num_features=5, hide_rest=False
)
lime_img_svm = mark_boundaries(temp_svm, mask_svm)

print("Running LIME on Custom CNN...")
explanation_cnn = explainer.explain_instance(
    img_np.astype(np.float64), predict_fn, top_labels=5, hide_color=0, num_samples=30
)
temp_cnn, mask_cnn = explanation_cnn.get_image_and_mask(
    explanation_cnn.top_labels[0], positive_only=True, num_features=5, hide_rest=False
)
lime_img_cnn = mark_boundaries(temp_cnn, mask_cnn)

print("Saving LIME comparison...")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img_np)
axes[0].set_title("Original Image (64x64)", fontsize=12, fontweight="bold")
axes[0].axis("off")

axes[1].imshow(lime_img_svm)
axes[1].set_title(f"LIME SVM (Baseline UTS)\nPredicted: {explanation_svm.top_labels[0]}", fontsize=11, fontweight="bold")
axes[1].axis("off")

axes[2].imshow(lime_img_cnn)
axes[2].set_title(f"LIME Custom CNN\nPredicted: {explanation_cnn.top_labels[0]}", fontsize=11, fontweight="bold")
axes[2].axis("off")

plt.tight_layout()
plt.savefig("outputs/lime_resnet18_digit.png", dpi=150)
plt.close()

print("Finished successfully! All comparison plots generated.")
