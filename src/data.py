"""Veri hattı: klasör yapısından görselleri okur, bölmeleri oluşturur, veri artırma uygular.

FER2013 klasör yapısı (Kaggle msambare/fer2013):
  data/fer2013/train/<duygu>/*.jpg   (28.709 görsel)
  data/fer2013/test/<duygu>/*.jpg    (7.178 görsel)
Duygular: angry, disgust, fear, happy, neutral, sad, surprise
Görseller 48x48 piksel, gri tonlamalı, yüz ortalanmış.
"""
from pathlib import Path
import json

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

IMG_SIZE = 48      # FER2013 görsellerinin özgün boyutu
CHANNELS = 1       # gri tonlama
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Arayüzde ve raporda gösterilecek Türkçe sınıf adları
TR_NAMES = {"angry": "Kızgın", "disgust": "İğrenme", "fear": "Korku", "happy": "Mutlu",
            "neutral": "Nötr", "sad": "Üzgün", "surprise": "Şaşkın"}


def scan_folder(root: str, classes=None):
    root = Path(root)
    if classes is None:
        classes = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    paths, labels = [], []
    for ci, c in enumerate(classes):
        for p in sorted((root / c).rglob("*")):
            if p.suffix.lower() in EXTS:
                paths.append(str(p))
                labels.append(ci)
    return np.array(paths), np.array(labels), classes


def load_image(path, size=IMG_SIZE):
    img = Image.open(path).convert("L")  # gri tonlama
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return img


def preload(paths, size=IMG_SIZE):
    """Tüm görselleri bir kez okuyup belleğe alır (CPU'da eğitimi ciddi hızlandırır).
    Bozuk dosyalar atlanır, geçerli indeksler döndürülür."""
    imgs, ok = [], []
    for i, p in enumerate(paths):
        try:
            imgs.append(np.asarray(load_image(p, size), dtype=np.uint8))
            ok.append(i)
        except Exception as e:
            print(f"[uyarı] okunamadı: {p} ({e})")
    return np.stack(imgs), np.array(ok)


def compute_mean_std(arr: np.ndarray):
    x = arr.astype(np.float32) / 255.0
    return [float(x.mean())], [float(x.std())]


def train_transform(mean, std, size=IMG_SIZE):
    # Veri artırma: yüzün konumu, ölçeği, açısı ve ışığındaki değişimlere dayanıklılık için.
    # Yatay çevirme duyguyu değiştirmez (yüz yaklaşık simetrik), dikey çevirme yapılmaz.
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),  # kısmi örtülmeye (gözlük, el) dayanıklılık
    ])


def eval_transform(mean, std, size=IMG_SIZE):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i], mode="L")), int(self.labels[i])


def make_holdout_split(labels, test_size=0.15, seed=42):
    """Ayrı bir test klasörü yoksa katmanlı bölme yapar (sınıf oranları korunur)."""
    idx = np.arange(len(labels))
    return train_test_split(idx, test_size=test_size, stratify=labels, random_state=seed)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
