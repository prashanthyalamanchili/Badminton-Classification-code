import os
import time
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from model_package import VideoDataset2, resize_tensor, create_paths_labels, load_model, update_plot, normalize_clip

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
trained_model_path = '/data/psxpy5/dataset/trained_model_rvsnr_3.pth'
ckpt = torch.load(trained_model_path, map_location=device)
print("Loaded ckpt from:", trained_model_path)
print("Keys:", ckpt.keys())
print("Epoch in ckpt:", ckpt.get("epoch", "NO_EPOCH_KEY"))
val_file = [
"/data/psxpy5/dataset/rvsnr/rvsnr8.txt",
"/data/psxpy5/dataset/rvsnr/rvsnr9.txt",
]

valPaths, valLabels = create_paths_labels(val_file)

transform = transforms.Compose([
    transforms.Lambda(lambda x: resize_tensor(x, size=(224, 224))),
    transforms.Lambda(normalize_clip)
])

val_dataset = VideoDataset2(valPaths, valLabels, 16, transform)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

checkpoint = torch.load(trained_model_path, map_location=device)

model = load_model('/data/psxpy5/dataset/i3d_resnet50_v1_kinetics400.yaml',num_classes=2)
model.load_state_dict(checkpoint['model_state_dict'])

optimizer = optim.Adam(model.parameters(), lr=1e-4)
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

start_epoch = checkpoint['epoch'] + 1  
from sklearn.metrics import confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
model.eval()
final_preds = []
final_labels = []

with torch.no_grad():
    for videos, labels in tqdm(val_loader, desc="Inference"):
        videos, labels = videos.to(device), labels.to(device)
        outputs = model(videos)

        preds = torch.argmax(outputs, dim=1)

        final_preds.extend(preds.cpu().numpy())
        final_labels.extend(labels.cpu().numpy())
print(torch.argmax(outputs, dim=1))
infer_accuracy = accuracy_score(final_labels, final_preds)
print(f"\nInference Accuracy: {infer_accuracy * 100:.2f}%")
class_names=["Non-Rally","Rally",]
cm = confusion_matrix(final_labels, final_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks(ticks=range(len(class_names)), labels=class_names)
plt.yticks(ticks=range(len(class_names)), labels=class_names)
plt.savefig("/data/psxpy5/dataset/rvsnr_cm5.jpg", dpi=300, bbox_inches='tight')
plt.show()

preds = final_preds
labels = final_labels

class_counts = Counter(labels)
correct_counts = Counter()

for p, l in zip(preds, labels):
    if p == l:
        correct_counts[l] += 1

print("\nPer-Class Correct Predictions:")

for cls in sorted(class_counts.keys()):
    total = class_counts[cls]
    correct = correct_counts[cls]
    print(f"Class {cls}: {correct}/{total} correct ({(correct/total)*100:.2f}%)")
ckpt = torch.load(trained_model_path, map_location=device)
print("Loaded ckpt from:", trained_model_path)
print("Keys:", ckpt.keys())
print("Epoch in ckpt:", ckpt.get("epoch", "NO_EPOCH_KEY"))

