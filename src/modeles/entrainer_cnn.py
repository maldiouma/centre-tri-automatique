# J'entraîne un CNN (transfer learning) sur le dataset équilibré et sans doublons
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from tqdm import tqdm

# Je charge les métadonnées équilibrées
meta = pd.read_parquet('C:/Users/aldio/OneDrive/Bureau/_Projet Vision Artificielle/donnees/metadata_equilibre.parquet')

# J'encode les labels
le = LabelEncoder()
meta['label_enc'] = le.fit_transform(meta['etiquette'])

# Je définis les transformations
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])
transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Je crée un Dataset personnalisé
class ImageDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        img = Image.open(self.df.loc[idx, 'chemin_fichier']).convert('RGB')
        img = self.transform(img)
        label = self.df.loc[idx, 'label_enc']
        return img, label

# Je prépare les DataLoaders
train_df = meta[meta['split'] == 'train']
val_df = meta[meta['split'] == 'val']
test_df = meta[meta['split'] == 'test']
train_ds = ImageDataset(train_df, transform_train)
val_ds = ImageDataset(val_df, transform_val)
test_ds = ImageDataset(test_df, transform_val)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

# Je charge un modèle pré-entraîné (ResNet18)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(le.classes_))
model = model.to(device)

# Je définis la loss et l'optimiseur
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# J'entraîne le modèle
best_val_acc = 0
for epoch in range(10):
    model.train()
    train_loss, train_correct, train_total = 0, 0, 0
    for imgs, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/10 - train'):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * imgs.size(0)
        _, preds = torch.max(outputs, 1)
        train_correct += (preds == labels).sum().item()
        train_total += imgs.size(0)
    train_acc = train_correct / train_total
    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/10 - val'):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += imgs.size(0)
    val_acc = val_correct / val_total
    print(f"Epoch {epoch+1}: train_acc={train_acc:.3f}, val_acc={val_acc:.3f}")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'modeles/resnet18_best.pth')
        print("J'ai sauvegardé le meilleur modèle (checkpoint)")

# J'évalue sur le test
model.load_state_dict(torch.load('modeles/resnet18_best.pth'))
model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for imgs, labels in tqdm(test_loader, desc='Test'):
        imgs = imgs.to(device)
        outputs = model(imgs)
        _, preds = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
print("Rapport de classification CNN :")
print(classification_report(y_true, y_pred, target_names=le.classes_))
print("Matrice de confusion CNN :")
print(confusion_matrix(y_true, y_pred))

import joblib
joblib.dump(le, 'modeles/label_encoder_cnn.joblib')
print("J'ai entraîné et sauvegardé le CNN (ResNet18) sur le dataset équilibré.")
