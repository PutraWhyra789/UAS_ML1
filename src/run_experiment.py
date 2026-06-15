import os
import random
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from lime import lime_image
from PIL import Image
from skimage.segmentation import mark_boundaries
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


# Set random seed for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)

torch.set_num_threads(2)
torch.set_num_interop_threads(2)

# Create outputs directory
os.makedirs("outputs", exist_ok=True)


# 1. Load All Images
def load_all_images(dataset_dir="Dataset"):
    classes = sorted(os.listdir(dataset_dir))
    all_data = []

    for c in classes:
        class_dir = os.path.join(dataset_dir, c)
        files = sorted([f for f in os.listdir(class_dir) if f.endswith(".jpg")])
        for f in files:
            img_path = os.path.join(class_dir, f)
            img = Image.open(img_path).convert("RGB").resize((64, 64))
            all_data.append((img, int(c)))

    return all_data


all_data = load_all_images()
print(f"Loaded {len(all_data)} images in total.")


# 2. Data Augmentation (Applied ONLY to Training Data in each fold)
def augment_data_list(pil_list, num_aug=9, seed=42):
    augmented_list = []
    random.seed(seed)

    aug_transform = transforms.Compose(
        [
            transforms.RandomRotation(15),
            transforms.RandomAffine(0, translate=(0.08, 0.08), scale=(0.92, 1.08)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    )

    for img, label in pil_list:
        # Keep original image
        augmented_list.append((img, label))

        # Generate augmented versions
        for _ in range(num_aug):
            aug_img = aug_transform(img)
            augmented_list.append((aug_img, label))

    return augmented_list


# 3. PyTorch Dataset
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


# Normalization transform for Deep Learning models
dl_transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# 4. Traditional Machine Learning Features extraction
def get_ml_features(pil_list):
    X = []
    y = []
    for img, label in pil_list:
        img_gray = img.convert("L")  # grayscale
        X.append(np.array(img_gray, dtype=np.float32).flatten() / 255.0)
        y.append(label)
    return np.array(X), np.array(y)


# 5. Model Definitions
# 5.1 Custom CNN (input 3x64x64)
class CustomCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CustomCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# 6. Training and Evaluation Functions
def train_dl_model(
    model, train_loader, epochs=5, lr=1e-3, weight_decay=1e-4, device="cpu"
):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
    return model


def predict_dl_model(model, loader, device="cpu"):
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.numpy())
    return np.array(all_preds), np.array(all_targets)


# 7. Stratified 5-Fold Cross Validation Loop
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model_names = [
    "SVM (Tanpa PCA)",
    "SVM + PCA",
    "Random Forest",
    "Custom CNN",
    "ResNet18",
    "MobileNetV2",
]
fold_results = {name: [] for name in model_names}
all_fold_preds = {name: [] for name in model_names}
all_fold_targets = {name: [] for name in model_names}

X_all_pil, y_all_np = zip(*all_data)
y_all_np = np.array(y_all_np)

print("\n--- Starting 5-Fold Cross Validation ---")

for fold, (train_idx, test_idx) in enumerate(skf.split(X_all_pil, y_all_np)):
    print(f"\n=== Fold {fold + 1}/5 ===")

    # Split
    train_pil = [all_data[i] for i in train_idx]
    test_pil = [all_data[i] for i in test_idx]

    # Augment ONLY training split
    train_pil_aug = augment_data_list(train_pil)
    print(
        f"Train size (augmented): {len(train_pil_aug)}, Test size (original): {len(test_pil)}"
    )

    # Extract features for traditional ML
    X_train_ml, y_train_ml = get_ml_features(train_pil_aug)
    X_test_ml, y_test_ml = get_ml_features(test_pil)

    # 7.1 SVM (Tanpa PCA) dengan GridSearchCV (Nested CV)
    svm_param_grid = {'C': [0.1, 1.0, 10.0], 'kernel': ['linear', 'rbf']}
    svm_grid = GridSearchCV(SVC(random_state=42), svm_param_grid, cv=3)
    svm_grid.fit(X_train_ml, y_train_ml)
    best_svm = svm_grid.best_estimator_
    preds_svm = best_svm.predict(X_test_ml)
    fold_results["SVM (Tanpa PCA)"].append(accuracy_score(y_test_ml, preds_svm))
    all_fold_preds["SVM (Tanpa PCA)"].extend(preds_svm)
    all_fold_targets["SVM (Tanpa PCA)"].extend(y_test_ml)

    # 7.2 SVM + PCA dengan GridSearchCV (Nested CV)
    pca = PCA(n_components=0.90, svd_solver='full', random_state=42)
    X_train_pca = pca.fit_transform(X_train_ml)
    X_test_pca = pca.transform(X_test_ml)
    svm_pca_grid = GridSearchCV(SVC(random_state=42), svm_param_grid, cv=3)
    svm_pca_grid.fit(X_train_pca, y_train_ml)
    best_svm_pca = svm_pca_grid.best_estimator_
    preds_svmpca = best_svm_pca.predict(X_test_pca)
    fold_results["SVM + PCA"].append(accuracy_score(y_test_ml, preds_svmpca))
    all_fold_preds["SVM + PCA"].extend(preds_svmpca)
    all_fold_targets["SVM + PCA"].extend(y_test_ml)

    # 7.3 Random Forest dengan GridSearchCV (Nested CV)
    rf_param_grid = {'n_estimators': [50, 100, 150], 'max_depth': [5, 10]}
    rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_param_grid, cv=3)
    rf_grid.fit(X_train_ml, y_train_ml)
    best_rf = rf_grid.best_estimator_
    preds_rf = best_rf.predict(X_test_ml)
    fold_results["Random Forest"].append(accuracy_score(y_test_ml, preds_rf))
    all_fold_preds["Random Forest"].extend(preds_rf)
    all_fold_targets["Random Forest"].extend(y_test_ml)

    # Prepare DL data loaders
    train_dataset = DigitDataset(train_pil_aug, transform=dl_transform)
    test_dataset = DigitDataset(test_pil, transform=dl_transform)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    # 7.4 Custom CNN
    cnn = CustomCNN()
    cnn = train_dl_model(cnn, train_loader, epochs=5, lr=1e-3)
    preds_cnn, targets_cnn = predict_dl_model(cnn, test_loader)
    fold_results["Custom CNN"].append(accuracy_score(targets_cnn, preds_cnn))
    all_fold_preds["Custom CNN"].extend(preds_cnn)
    all_fold_targets["Custom CNN"].extend(targets_cnn)

    # 7.5 ResNet18
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.fc = nn.Linear(resnet.fc.in_features, 10)
    resnet = train_dl_model(resnet, train_loader, epochs=5, lr=5e-4)
    preds_res, targets_res = predict_dl_model(resnet, test_loader)
    fold_results["ResNet18"].append(accuracy_score(targets_res, preds_res))
    all_fold_preds["ResNet18"].extend(preds_res)
    all_fold_targets["ResNet18"].extend(targets_res)

    # 7.6 MobileNetV2
    mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    mobilenet.classifier[1] = nn.Linear(mobilenet.classifier[1].in_features, 10)
    mobilenet = train_dl_model(mobilenet, train_loader, epochs=5, lr=5e-4)
    preds_mb, targets_mb = predict_dl_model(mobilenet, test_loader)
    fold_results["MobileNetV2"].append(accuracy_score(targets_mb, preds_mb))
    all_fold_preds["MobileNetV2"].extend(preds_mb)
    all_fold_targets["MobileNetV2"].extend(targets_mb)

# Calculate Statistics
summary_rows = []
for name in model_names:
    accs = fold_results[name]
    mean_acc = np.mean(accs)
    std_acc = np.std(accs)

    # Aggregated metrics across all folds
    y_true = np.array(all_fold_targets[name])
    y_pred = np.array(all_fold_preds[name])
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    summary_rows.append(
        {
            "Model": name,
            "Mean Accuracy": mean_acc,
            "Std Dev": std_acc,
            "Aggregated Precision": precision,
            "Aggregated Recall": recall,
            "Aggregated F1-Score": f1,
        }
    )

df_summary = pd.DataFrame(summary_rows)
print("\n=== 5-FOLD CROSS-VALIDATION SUMMARY ===")
print(df_summary.to_string(index=False))

# Save summary to CSV
df_summary.to_csv("outputs/model_comparison.csv", index=False)

# 8. VISUALIZATIONS
# 8.1 Plot Mean Accuracies with Standard Deviation Error Bars
plt.figure(figsize=(10, 6))
bars = plt.bar(
    df_summary["Model"],
    df_summary["Mean Accuracy"],
    yerr=df_summary["Std Dev"],
    color=["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a"],
    edgecolor="black",
    capsize=8,
    width=0.6,
)
plt.title(
    "Rata-rata Akurasi Model dengan Error Bar (5-Fold Cross-Validation)",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
plt.ylabel("Akurasi Rata-rata", fontsize=12)
plt.ylim(0, 1.1)
plt.grid(axis="y", linestyle="--", alpha=0.7)

# Add values above bars
for idx, bar in enumerate(bars):
    yval = bar.get_height()
    stdval = df_summary.loc[idx, "Std Dev"]
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        yval + stdval + 0.02,
        f"{yval:.2%} ± {stdval:.2%}",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=9,
    )

plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150)
plt.close()

# 8.2 Save Aggregated Confusion Matrices
for name in model_names:
    y_true = np.array(all_fold_targets[name])
    y_pred = np.array(all_fold_preds[name])
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=range(10),
        yticklabels=range(10),
    )
    plt.title(
        f"Aggregated Confusion Matrix - {name}\n(Total 100 Citra Teruji)",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"outputs/confusion_matrix_{name.replace(' ', '_')}.png", dpi=150)
    plt.close()

# 9. Train final production model on ALL augmented data
torch_model_names = ["Custom CNN", "ResNet18", "MobileNetV2"]
best_overall_row = df_summary.sort_values(
    ["Mean Accuracy", "Aggregated F1-Score"], ascending=False
).iloc[0]
best_torch_row = df_summary[df_summary["Model"].isin(torch_model_names)].sort_values(
    ["Mean Accuracy", "Aggregated F1-Score"], ascending=False
).iloc[0]
best_torch_model_name = best_torch_row["Model"]

print(
    "\nBest model from 5-Fold CV: "
    f"{best_overall_row['Model']} ({best_overall_row['Mean Accuracy']:.2%})"
)
if best_overall_row["Model"] != best_torch_model_name:
    print(
        "Best overall model is not a PyTorch model. "
        f"outputs/best_model.pth will use the best PyTorch model: {best_torch_model_name}."
    )
else:
    print(f"outputs/best_model.pth will use: {best_torch_model_name}")

print("\nTraining final production models on all 1000 augmented images...")
all_data_augmented = augment_data_list(all_data)
train_dataset_final = DigitDataset(all_data_augmented, transform=dl_transform)
train_loader_final = DataLoader(train_dataset_final, batch_size=16, shuffle=True)

trained_torch_models = {}

print("Training final production Custom CNN model...")
final_model = CustomCNN()
final_model = train_dl_model(final_model, train_loader_final, epochs=8, lr=1e-3)
trained_torch_models["Custom CNN"] = final_model
torch.save(final_model.state_dict(), "outputs/custom_cnn.pth")
print("Saved Custom CNN weights to outputs/custom_cnn.pth")

print("Training final production ResNet18 model on all 1000 augmented images...")
final_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
final_resnet.fc = nn.Linear(final_resnet.fc.in_features, 10)
final_resnet = train_dl_model(final_resnet, train_loader_final, epochs=8, lr=5e-4)
trained_torch_models["ResNet18"] = final_resnet
torch.save(final_resnet.state_dict(), "outputs/resnet18.pth")
print("Saved ResNet18 weights to outputs/resnet18.pth")

print("Training final production MobileNetV2 model on all 1000 augmented images...")
final_mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
final_mobilenet.classifier[1] = nn.Linear(final_mobilenet.classifier[1].in_features, 10)
final_mobilenet = train_dl_model(final_mobilenet, train_loader_final, epochs=8, lr=5e-4)
trained_torch_models["MobileNetV2"] = final_mobilenet
torch.save(final_mobilenet.state_dict(), "outputs/mobilenetv2.pth")
print("Saved final MobileNetV2 weights to outputs/mobilenetv2.pth")

best_final_model = trained_torch_models[best_torch_model_name]
torch.save(best_final_model.state_dict(), "outputs/best_model.pth")
best_model_info = {
    "selected_model": best_torch_model_name,
    "selection_metric": "Mean Accuracy",
    "selection_source": "5-Fold Stratified Cross-Validation",
    "mean_accuracy": float(best_torch_row["Mean Accuracy"]),
    "std_dev": float(best_torch_row["Std Dev"]),
    "aggregated_f1_score": float(best_torch_row["Aggregated F1-Score"]),
    "overall_best_model": best_overall_row["Model"],
    "overall_best_mean_accuracy": float(best_overall_row["Mean Accuracy"]),
    "saved_path": "outputs/best_model.pth",
}
with open("outputs/best_model_info.json", "w", encoding="utf-8") as f:
    json.dump(best_model_info, f, indent=2)
print(
    f"Saved TRUE best PyTorch model ({best_torch_model_name}) "
    "to outputs/best_model.pth"
)

print("Training final production SVM model on all 1000 augmented images...")
X_train_final, y_train_final = get_ml_features(all_data_augmented)
final_svm = SVC(kernel='linear', C=1.0, probability=True, random_state=42)
final_svm.fit(X_train_final, y_train_final)

# 10. Generate Grad-CAM and LIME visualizations on a sample image using the final model
# Hook-based Grad-CAM
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.features = None

        self.forward_hook = target_layer.register_forward_hook(self.save_features)
        self.backward_hook = target_layer.register_full_backward_hook(
            self.save_gradients
        )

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


# Generate Grad-CAM for one test image
sample_img, sample_label = all_data[0] # first image (digit 0)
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
print("Grad-CAM comparison saved to outputs/gradcam_resnet18_digit.png")

# LIME on Custom CNN and SVM final models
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

# Explain SVM (Baseline UTS)
print("Running LIME on SVM (Baseline UTS)...")
explanation_svm = explainer.explain_instance(
    img_np.astype(np.float64), predict_fn_svm, top_labels=5, hide_color=0, num_samples=30
)
temp_svm, mask_svm = explanation_svm.get_image_and_mask(
    explanation_svm.top_labels[0], positive_only=True, num_features=5, hide_rest=False
)
lime_img_svm = mark_boundaries(temp_svm, mask_svm)

# Explain Custom CNN (from scratch)
print("Running LIME on Custom CNN...")
explanation_cnn = explainer.explain_instance(
    img_np.astype(np.float64), predict_fn, top_labels=5, hide_color=0, num_samples=30
)
temp_cnn, mask_cnn = explanation_cnn.get_image_and_mask(
    explanation_cnn.top_labels[0], positive_only=True, num_features=5, hide_rest=False
)
lime_img_cnn = mark_boundaries(temp_cnn, mask_cnn)

# Plot side-by-side LIME comparison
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
print("LIME comparison saved to outputs/lime_resnet18_digit.png")
# 11. Write predict.py
demo_code = """import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import sys
import os

# Batasi thread CPU agar tidak membuat komputer lag/hang
torch.set_num_threads(2)
torch.set_num_interop_threads(2)

def get_model():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)
    return model

def predict(img_path, weights_path='outputs/mobilenetv2.pth'):
    if not os.path.exists(img_path):
        print(f"Error: File {img_path} not found.")
        return

    # Load MobileNetV2 model
    model = get_model()
    model.load_state_dict(torch.load(weights_path, map_location='cpu'))
    model.eval()

    # Load and preprocess image
    img = Image.open(img_path).convert('RGB').resize((64, 64))
    transform = transforms.Compose([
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

with open("predict.py", "w") as f:
    f.write(demo_code)
print("Created predict.py demo script.")
