import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os

# ======================
# DATASET PATHS
# ======================
TRAIN_DIR = r"E:\bird_dataset\train"
VAL_DIR = r"E:\bird_dataset\val"

# ======================
# TRAINING SETTINGS
# ======================
NUM_CLASSES = 15
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001

# ======================
# TRANSFORMS
# ======================
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ======================
# DATASETS & LOADERS
# ======================
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transforms)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

class_names = train_dataset.classes
print("Classes detected:", class_names)
print("Number of classes:", len(class_names))

# ======================
# MODEL
# ======================
model = models.resnet50(pretrained=True)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

device = torch.device("cpu")
model.to(device)

# ======================
# TRAINING LOOP
# ======================
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {running_loss:.4f}")

print("Training finished.")

# ======================
# SAVE MODEL
# ======================
os.makedirs("../app/model", exist_ok=True)
torch.save(model.state_dict(), "../app/model/resnet50_birds15.pth")

print("Model saved as resnet50_birds15.pth")
