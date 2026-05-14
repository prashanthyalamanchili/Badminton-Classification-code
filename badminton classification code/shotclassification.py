import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_video
from torchvision import transforms
import matplotlib.pyplot as plt
from IPython.display import clear_output
from model_package import VideoDataset2, resize_tensor, create_paths_labels, load_model, update_plot, normalize_clip
from torch.utils.data import WeightedRandomSampler
cm_dir = "/data/psxpy5/dataset/confusion_matrices_sc"
os.makedirs(cm_dir, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


train_file = [
    "/data/psxpy5/dataset/train_input.txt",
]
val_file = [
    "/data/psxpy5/dataset/val_input.txt",
]

trainPaths, trainLabels = create_paths_labels(train_file)
valPaths, valLabels = create_paths_labels(val_file)

transform = transforms.Compose([
    transforms.Lambda(lambda x: resize_tensor(x, size=(224, 224))),
    transforms.Lambda(normalize_clip)
])

train_dataset = VideoDataset2(trainPaths, trainLabels, 16, transform)
val_dataset = VideoDataset2(valPaths, valLabels, 16, transform)

from collections import Counter
labels = [label for _, _, label in train_dataset.samples]
counts = Counter(labels)
print("Train class distribution:", counts)
class_weights = {c: 1.0 / counts[c] for c in counts}
sample_weights = [class_weights[y] for y in labels]
sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=6,
    sampler=sampler,
    shuffle=False   
)

val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

import numpy as np

from collections import Counter

label_counts = Counter([label for _, _, label in train_dataset.samples])

print("Train class distribution (number of 16-frame clips):")
for label, count in sorted(label_counts.items()):
    print(f"Class {label}: {count} samples")

model = load_model('/data/psxpy5/dataset/i3d_resnet50_v1_kinetics400.yaml', num_classes=7)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 15
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []
best_val_acc = 0.0
best_epoch = 0
import copy
best_model_state = copy.deepcopy(model.state_dict())
best_optimizer_state = copy.deepcopy(optimizer.state_dict())

for epoch in range(1, num_epochs + 1):
    start = time.time()
    tqdm.write(f"\nEpoch {epoch}/{num_epochs}")
    model.train()
    total_loss = 0.0
    correct_train = 0
    total_train = 0

    batch_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", leave=False)

    for videos, labels in batch_bar:
        videos, labels = videos.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(videos)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * videos.size(0)

        preds = torch.argmax(outputs, dim=1)
        correct_train += (preds == labels).sum().item()
        total_train += labels.size(0)

        batch_bar.set_postfix(loss=f"{loss.item():.4f}")

    epoch_train_loss = total_loss / len(train_loader.dataset)
    epoch_train_acc = correct_train / total_train

    train_losses.append(epoch_train_loss)
    train_accuracies.append(epoch_train_acc)
    model.eval()
    val_loss_total = 0.0
    correct_val = 0
    total_val = 0
    all_val_preds = []   
    all_val_labels = []  

    with torch.no_grad():
        val_bar = tqdm(val_loader, desc="Validating", leave=False)
        for videos, labels in val_bar:
            videos, labels = videos.to(device), labels.to(device)

            outputs = model(videos)
            loss = criterion(outputs, labels)

            val_loss_total += loss.item() * videos.size(0)

            preds = torch.argmax(outputs, dim=1)
            correct_val += (preds == labels).sum().item()
            total_val += labels.size(0)

            all_val_preds.extend(preds.cpu().numpy())
            all_val_labels.extend(labels.cpu().numpy())

    epoch_val_loss = val_loss_total / len(val_loader.dataset)
    epoch_val_acc = correct_val / total_val

    val_losses.append(epoch_val_loss)
    val_accuracies.append(epoch_val_acc)

    tqdm.write(
        f"Epoch {epoch}/{num_epochs} | "
        f"Train Loss: {epoch_train_loss:.4f} | "
        f"Train Acc: {epoch_train_acc:.4f} | "
        f"Val Loss: {epoch_val_loss:.4f} | "
        f"Val Acc: {epoch_val_acc:.4f} | "
        f"Time: {time.time() - start:.2f}s"
    )
    update_plot(epoch, train_losses, val_accuracies, num_epochs)
    if epoch_val_acc > best_val_acc:
        best_val_acc = epoch_val_acc
        best_epoch = epoch
        best_model_state = copy.deepcopy(model.state_dict())
        best_optimizer_state = copy.deepcopy(optimizer.state_dict())

    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    cm = confusion_matrix(all_val_labels, all_val_preds)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=range(cm.shape[1]),
        yticklabels=range(cm.shape[0])
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.title(
        f"Epoch {epoch}\n"
        f"Train Loss: {epoch_train_loss:.4f} | "
        f"Train Acc: {epoch_train_acc:.4f} | "
        f"Val Acc: {epoch_val_acc:.4f}"
    )

    cm_path = os.path.join(cm_dir, f"c_m_e{epoch}.png")
    plt.savefig(cm_path, dpi=200, bbox_inches="tight")
    plt.close()

    print(f" Saved confusion matrix: {cm_path}")

save_path = "/data/psxpy5/dataset/shot_model_12.pth"

torch.save(
    {
        'epoch': best_epoch,
        'model_state_dict': best_model_state,
        'optimizer_state_dict': best_optimizer_state,
        'best_val_acc': best_val_acc,
    },
    save_path
)

print(
    f"\nBest model saved from epoch {best_epoch} "
    f"with Validation Accuracy = {best_val_acc:.4f}"
)
