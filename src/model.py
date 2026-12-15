"""Sıfırdan yazılmış CNN modeli (önceden eğitilmiş ağırlık KULLANILMAZ).

Mimari: 4 aşamalı artık (residual) evrişimli ağ.
  Giriş 1x48x48 (gri yüz görüntüsü)
  Stem: Conv3x3(32) -> BN -> ReLU                 -> 32x48x48
  Aşama 1: ResBlock(32->64,   stride 2)           -> 64x24x24
  Aşama 2: ResBlock(64->128,  stride 2)           -> 128x12x12
  Aşama 3: ResBlock(128->256, stride 2)           -> 256x6x6
  Aşama 4: ResBlock(256->256, stride 1)           -> 256x6x6  (Grad-CAM bu 6x6 haritadan)
  Global Average Pooling -> Dropout(0.4) -> Linear(num_classes)

Neden artık bağlantı? Derin ağlarda gradyan kaybolmasını azaltır, eğitim daha kararlı olur.
Neden BatchNorm? Her katmanın girdisini normalize eder, daha yüksek öğrenme oranı ve hızlı yakınsama sağlar.
Neden GAP? Tam bağlantılı katmana göre çok daha az parametre, aşırı öğrenmeyi azaltır ve Grad-CAM'e uygundur.
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            # Boyut değişince kısa yol 1x1 evrişimle eşlenir
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class KendiCNN(nn.Module):
    def __init__(self, num_classes: int, in_ch: int = 1, widths=(32, 64, 128, 256, 256),
                 strides=(2, 2, 2, 1), depths=(1, 1, 1, 1), dropout: float = 0.4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True)
        )
        layers = []
        for i in range(4):
            layers.append(ResBlock(widths[i], widths[i + 1], stride=strides[i]))
            for _ in range(depths[i] - 1):  # aşama içinde ek bloklar (boyut değişmez)
                layers.append(ResBlock(widths[i + 1], widths[i + 1], stride=1))
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(widths[-1], num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(self.stem(x))
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))

    @property
    def last_conv_block(self):
        """Grad-CAM için son evrişim bloğu."""
        return self.features[-1]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = KendiCNN(num_classes=7)
    print(m)
    print("Eğitilebilir parametre sayısı:", f"{count_params(m):,}")
    print(m(torch.randn(2, 1, 48, 48)).shape)


class BaselineCNN(nn.Module):
    """Karşılaştırma (ablation) için sade CNN: artık bağlantı yok, BatchNorm yok.
    Ana modelin tasarım kararlarının gerçekten işe yarayıp yaramadığını
    istatistiksel olarak test etmek için kullanılır (McNemar / eşleştirilmiş t-testi)."""

    def __init__(self, num_classes: int, in_ch: int = 1):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(in_ch, 32), blk(32, 64), blk(64, 128), blk(128, 128))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))

    @property
    def last_conv_block(self):
        return self.features[-1]


class Ensemble(nn.Module):
    """Farklı tohumlarla (seed) eğitilmiş aynı mimarideki modellerin logit ortalaması.
    Her model farklı hatalar yaptığı için ortalama daha kararlı ve genelde daha doğrudur."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        return torch.stack([m(x) for m in self.members]).mean(0)

    @property
    def last_conv_block(self):
        return self.members[0].last_conv_block


def build_model(arch: str, num_classes: int, in_ch: int = 1) -> nn.Module:
    if arch == "kendi_cnn":
        return KendiCNN(num_classes, in_ch)
    if arch == "kendi_cnn_v2":
        # v2: daha geniş (1,5x kanal) ve daha derin (orta aşamalarda 2'şer blok), dropout 0,5
        return KendiCNN(num_classes, in_ch, widths=(48, 96, 192, 384, 384), depths=(1, 2, 2, 1), dropout=0.5)
    if arch == "baseline":
        return BaselineCNN(num_classes, in_ch)
    raise ValueError(f"Bilinmeyen mimari: {arch}")
