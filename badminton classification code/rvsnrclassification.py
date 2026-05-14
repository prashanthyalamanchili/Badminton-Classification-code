import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import recall_score
from model_package import VideoDataset2, resize_tensor, create_paths_labels, load_model
from model_package import normalize_clip
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------
# File paths
# -----------------------------
train_file = [
    "/data/psxpy5/dataset/rvsnr/rvsnr1.txt",
    "/data/psxpy5/dataset/rvsnr/rvsnr2.txt",
    "/data/psxpy5/dataset/rvsnr/rvsnr3.txt",
    "/data/psxpy5/dataset/rvsnr/rvsnr4.txt",
    "/data/psxpy5/dataset/rvsnr/rvsnr5.txt",
    "/data/psxpy5/dataset/rvsnr/rvsnr6.txt",
    "/data/psxpy5/dataset/rvsnr/rvsnr7.txt",
]

val_file = [
    "/data/psxpy5/dataset/rvsnr/rvsnr8.txt",
    "/data/psxpy5/dataset/rvsnr/rvsnr9.txt",
]

trainPaths, trainLabels = create_paths_labels(train_file)
valPaths, valLabels = create_paths_labels(val_file)

print(f"Total training samples: {len(trainPaths)}")
print(f"Total validation samples: {len(valPaths)}")

transform = transforms.Compose([
    transforms.Lambda(lambda x: resize_tensor(x, size=(224, 224))),
    transforms.Lambda(normalize_clip)
])

train_dataset = VideoDataset2(trainPaths, trainLabels, 16, transform)
val_dataset = VideoDataset2(valPaths, valLabels, 16, transform)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

model = load_model(
    '/data/psxpy5/dataset/i3d_resnet50_v1_kinetics400.yaml',
    num_classes=2
)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 15
train_losses = []
val_losses = []
val_accuracies = []
recall_non_rally_list = []
recall_rally_list = []

log_file = "training_log_rvsnr.txt"

with open(log_file, "w") as f:
    f.write("Epoch\tTrain_Loss\tVal_Loss\tVal_Accuracy\tRecall_NonRally\tRecall_Rally\n")

for epoch in range(1, num_epochs + 1):
    print(f"\nEpoch {epoch}/{num_epochs}")
    start = time.time()

    model.train()
    total_train_loss = 0.0

    train_bar = tqdm(train_loader, desc=f"Training Epoch {epoch}", leave=False)

    for videos, labels in train_bar:
        videos, labels = videos.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(videos)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * videos.size(0)
        train_bar.set_postfix(loss=loss.item())

    epoch_train_loss = total_train_loss / len(train_loader.dataset)
    train_losses.append(epoch_train_loss)
    model.eval()
    total_val_loss = 0.0
    correct, total = 0, 0

    all_preds = []
    all_true = []

    with torch.no_grad():
        val_bar = tqdm(val_loader, desc=f"Validating Epoch {epoch}", leave=False)

        for videos, labels in val_bar:
            videos, labels = videos.to(device), labels.to(device)

            outputs = model(videos)
            loss = criterion(outputs, labels)
            preds = torch.argmax(outputs, dim=1)

            total_val_loss += loss.item() * videos.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_true.extend(labels.cpu().numpy())

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_val_loss = total_val_loss / len(val_loader.dataset)
    accuracy = correct / total

    recall_per_class = recall_score(all_true, all_preds, labels=[0, 1], average=None, zero_division=0)
    recall_non_rally = recall_per_class[0]
    recall_rally = recall_per_class[1]

    val_losses.append(epoch_val_loss)
    val_accuracies.append(accuracy)
    recall_non_rally_list.append(recall_non_rally)
    recall_rally_list.append(recall_rally)

    epoch_time = time.time() - start

    print(f"Train Loss      : {epoch_train_loss:.4f}")
    print(f"Validation Loss : {epoch_val_loss:.4f}")
    print(f"Validation Acc  : {accuracy:.4f}")
    print(f"Recall Non-Rally: {recall_non_rally:.4f}")
    print(f"Recall Rally    : {recall_rally:.4f}")
    print(f"Epoch Time      : {epoch_time:.2f} sec")

    with open(log_file, "a") as f:
        f.write(
            f"{epoch}\t"
            f"{epoch_train_loss:.4f}\t"
            f"{epoch_val_loss:.4f}\t"
            f"{accuracy:.4f}\t"
            f"{recall_non_rally:.4f}\t"
            f"{recall_rally:.4f}\n"
        )

save_path = '/data/psxpy5/dataset/trained_model_rvsnr_3.pth'
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': epoch_train_loss,
}, save_path)

print(f"\nModel saved to: {save_path}")
print(f"Training log saved to: {log_file}")
