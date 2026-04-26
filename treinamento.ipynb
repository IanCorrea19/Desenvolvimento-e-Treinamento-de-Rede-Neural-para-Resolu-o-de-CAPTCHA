import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import zipfile
import io
import shutil
from google.colab import drive

drive.mount('/content/drive')

DRIVE_FOLDER = '/content/drive/MyDrive/FINAL AMEM'
ZIP_DRIVE = os.path.join(DRIVE_FOLDER, '3700_imagens.zip')
CSV_PATH = os.path.join(DRIVE_FOLDER, 'predicoes_finais.csv')

ZIP_LOCAL = '/content/3700imagens.zip'
MODEL_SAVE_PATH = os.path.join(DRIVE_FOLDER, 'modelo_FINAL.pth')

if not os.path.exists(ZIP_LOCAL):
    print("Copiando ZIP para o disco local do Colab...")
    shutil.copy(ZIP_DRIVE, ZIP_LOCAL)
    print("Cópia finalizada!")

class CaptchaZipDataset(Dataset):
    def __init__(self, csv_file, zip_path, transform=None):
        self.df = pd.read_csv(csv_file)
        self.zip_path = zip_path
        self.transform = transform
        self.vocab = "_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        self.char_to_idx = {char: i for i, char in enumerate(self.vocab)}
        self.max_len = 6

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = str(self.df.iloc[idx, 0])
        if not img_name.lower().endswith('.png'): img_name += '.png'

        with zipfile.ZipFile(self.zip_path, 'r') as z:
            try:
                img_bytes = z.read(img_name)
                image = Image.open(io.BytesIO(img_bytes)).convert('L')
            except KeyError:
                image = Image.new('L', (128, 64))

        label_text = str(self.df.iloc[idx, 1]).ljust(self.max_len, '_')[:self.max_len]
        label = torch.tensor([self.char_to_idx[c] for c in label_text], dtype=torch.long)

        if self.transform:
            image = self.transform(image)
        return image, label

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)

class CaptchaNet25(nn.Module):
    def __init__(self, num_classes):
        super(CaptchaNet25, self).__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.layer1 = self._make_layer(64, 64, blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, blocks=3, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=3, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 6))
        self.rnn = nn.LSTM(512, 256, num_layers=3, bidirectional=True, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.initial(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).squeeze(2).permute(0, 2, 1)
        x, _ = self.rnn(x)
        return self.fc(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Rodando em: {device}")

transform = transforms.Compose([
    transforms.Resize((64, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = CaptchaZipDataset(CSV_PATH, ZIP_LOCAL, transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

model = CaptchaNet25(num_classes=len(dataset.vocab)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0003)

print("Iniciando treinamento...")
for epoch in range(90):
    model.train()
    loss_total = 0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        output = model(imgs)
        loss = criterion(output.permute(0, 2, 1), lbls)
        loss.backward()
        optimizer.step()
        loss_total += loss.item()

    if epoch % 5 == 0:
        print(f"Época {epoch} | Loss: {loss_total/len(loader):.4f}")
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
