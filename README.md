<div align="center">

# Yüz İfadesinden Duygu Tanıma (FER2013)

**Sıfırdan (From-Scratch) Artık Bağlantılı CNN, İstatistiksel Değerlendirme Hattı ve Grad-CAM Destekli Gradio Arayüzü**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-4%2B-FF7C00?logo=gradio&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-FER2013%20(35.887)-4B8BBE)
![Training](https://img.shields.io/badge/Training-From%20Scratch-2EA44F)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-70.79%25-brightgreen)
![Macro F1](https://img.shields.io/badge/Macro--F1-0.6761-blue)
![ROC AUC](https://img.shields.io/badge/ROC--AUC-0.9149-blueviolet)
![YuNet](https://img.shields.io/badge/Face%20Detection-OpenCV%20YuNet-009688)
![Grad-CAM](https://img.shields.io/badge/Explainability-Ensemble%20Grad--CAM-E65100)
![Modes](https://img.shields.io/badge/UI-Image%20%7C%20Video%20%7C%20Live-673AB7)

</div>

---

## Proje Özeti

Bu proje, **FER2013** veri kümesi üzerinde önceden eğitilmiş hiçbir ağırlık (pretrained weights) kullanılmadan **sıfırdan** eğitilmiş artık bağlantılı evrişimli sinir ağlarını (`KendiCNN` / `KendiCNN v2`), sade bir temel modelle (`BaselineCNN`) yapılan **istatistiksel kıyaslama raporlarını** ve görsel, video ile canlı kamera destekli etkileşimli **Gradio** web arayüzünü içerir.

- **Ana model (`kendi_cnn_v2`):** Farklı rastgele tohumlarla (seed) eğitilmiş **3 modelden oluşan topluluk (Ensemble)** + **yatay çevirme TTA (Test-Time Augmentation)** ile `7.178` test görselinde **%70,79** doğruluk ve **0,9149** makro ROC-AUC elde eder.
- **İstatistiksel doğrulama:** `evaluate.py` betiği; 1000 örneklemli bootstrap %95 güven aralıkları, sınıf bazlı özgüllük (specificity), **McNemar testi** ve 5-katlı çapraz doğrulama üzerinden **eşleştirilmiş t-testi** üretir.
- **Gelişmiş yüz tespiti & açıklanabilirlik:** **OpenCV YuNet** (yedek: Haar Cascade) ile yüzler ve 5 yüz işareti tespit edilir, göz koordinatlarına göre yüz hizalaması uygulanır ve 3 üyenin tamamından hesaplanan gerçek **Ensemble Grad-CAM** ısı haritasıyla modelin odaklandığı bölge gösterilir.
- **3 sekmeli çok modlu arayüz (`app.py`):** Tek/çoklu fotoğraf analizi, yüklenen videolardan **duygu zaman çizelgesi** çıkarımı ve **canlı web kamerası akışı**.

---

## Çıkarım Akışı (Inference Pipeline)

```mermaid
flowchart LR
    A["Görsel / URL / Video / Canlı Kamera"] --> B["OpenCV YuNet veya Haar Cascade Yüz Tespiti"]
    B --> C["Göz Noktalarına Göre Hizalama + 48×48 Gri Kırpma"]
    C --> D["KendiCNN v2 (3'lü Ensemble + Opsiyonel TTA)"]
    D --> E["Görsel: 7 Olasılık + Ensemble Grad-CAM"]
    D --> F["Video: Duygu Zaman Çizelgesi + Öne Çıkan Kareler"]
    D --> G["Canlı Akış: Anlık Tahmin + Son 30 sn Grafiği"]
```

---

## Model Mimarileri

Tüm mimariler [`src/model.py`](src/model.py) içinde sıfırdan tanımlanmıştır (`1×48×48` gri tonlamalı giriş, `7` çıkış sınıfı):

| Mimari (`--arch`) | Yapısal Özellikler | Katman Genişlikleri & Derinlik | Parametre Sayısı |
|---|---|---|---:|
| **`baseline`** (`BaselineCNN`) | Artık bağlantı yok, BatchNorm yok; 4×(`Conv3×3 + ReLU + MaxPool2×2`), GAP, Linear | `32 → 64 → 128 → 128` | **241.159** |
| **`kendi_cnn`** (`KendiCNN`) | Stem + 4 aşamalı `ResBlock` (BatchNorm + 1×1 shortcut), GAP, `Dropout(0.4)`, Linear | `widths=(32, 64, 128, 256, 256)`, `depths=(1, 1, 1, 1)` | **2.389.735** |
| **`kendi_cnn_v2`** (`KendiCNN`) | Genişletilmiş/derinleştirilmiş `ResBlock` omurgası, GAP, `Dropout(0.5)`, Linear | `widths=(48, 96, 192, 384, 384)`, `depths=(1, 2, 2, 1)` | **8.692.567** *(3'lü topluluk: 26.077.701)* |

> **Veri artırma (Data Augmentation — [`src/data.py`](src/data.py)):** Eğitim sırasında `RandomResizedCrop(scale=(0.8, 1.0))`, `RandomHorizontalFlip`, `RandomRotation(10°)`, `ColorJitter(brightness=0.3, contrast=0.3)` ve kısmi örtülmelere (gözlük, el vb.) dayanıklılık için `RandomErasing(p=0.25)` uygulanmıştır.

---

## Veri Kümesi (FER2013)

- **Toplam görsel:** `35.887` (**Eğitim havuzu:** `28.709` | **Test kümesi:** `7.178`)
- **Format:** `48×48` piksel, tek kanal gri tonlamalı (ortalama: `0.5077`, standart sapma: `0.2551`)

| Sınıf (EN) | Sınıf (TR) | Toplam Görsel | Test Kümesi Desteği |
|---|---|---:|---:|
| `happy` | Mutlu | 8.989 | 1.774 |
| `neutral` | Nötr | 6.198 | 1.233 |
| `sad` | Üzgün | 6.077 | 1.247 |
| `fear` | Korku | 5.121 | 1.024 |
| `angry` | Kızgın | 4.953 | 958 |
| `surprise` | Şaşkın | 4.002 | 831 |
| `disgust` | İğrenme | 547 | 111 |

---

## Değerlendirme Sonuçları

Ayrıntılı raporlar [`outputs/kendi_cnn_v2/rapor/rapor.md`](outputs/kendi_cnn_v2/rapor/rapor.md) ve [`outputs/baseline/rapor/rapor.md`](outputs/baseline/rapor/rapor.md) dosyalarında yer almaktadır.

### 1. Model Karşılaştırması (`kendi_cnn_v2` vs `baseline` — Test Kümesi, `n = 7.178`)

| Metrik | `kendi_cnn_v2` (3'lü Ensemble + TTA) | `kendi_cnn_v2` %95 GA (Bootstrap) | `baseline` |
|---|---:|---|---:|
| **Accuracy** | **0.7079** | `[0.6971, 0.7183]` | 0.6120 |
| **Balanced Accuracy** | **0.6999** | — | 0.6277 |
| **Precision (Macro)** | **0.6643** | `[0.6505, 0.6779]` | 0.5627 |
| **Recall (Macro)** | **0.6999** | `[0.6851, 0.7150]` | 0.6277 |
| **F1-Score (Macro)** | **0.6761** | `[0.6621, 0.6889]` | 0.5656 |
| **F1-Score (Weighted)** | **0.7070** | — | 0.6192 |
| **Matthews Corrcoef (MCC)** | **0.6485** | `[0.6359, 0.6607]` | 0.5393 |
| **Cohen's Kappa** | **0.6478** | `[0.6352, 0.6600]` | 0.5371 |
| **ROC-AUC (OvR Macro)** | **0.9149** | — | 0.8920 |
| **Top-2 Accuracy** | **0.7836** | — | 0.7641 |
| **Log Loss** | **1.0218** | — | 1.1655 |

#### İstatistiksel Anlamlılık Testleri
- **McNemar Testi (Test Kümesi):** `kendi_cnn_v2` doğru / `baseline` yanlış = **1.083**, tersi = **395** → $p = 2.027 \times 10^{-71}$ ($\alpha = 0.05$ düzeyinde istatistiksel olarak anlamlı üstünlük).
- **5-Katlı Çapraz Doğrulama (Eğitim Havuzu):** `kendi_cnn_v2` ortalama doğruluk `0.6382 ± 0.0046` (Makro-F1: `0.5920 ± 0.0053`), `baseline` ortalama doğruluk `0.5508 ± 0.0042` (Makro-F1: `0.5006 ± 0.0045`). Katlardaki Makro-F1 için **eşleştirilmiş t-testi:** $t = 44.804,\ p = 1.484 \times 10^{-6}$.

### 2. Bileşen Katkısı (Ablation — `outputs/kendi_cnn_v2/ablation.json`)

| Yapılandırma | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | MCC |
|---|---:|---:|---:|---:|---:|
| Tek Model (`kendi_cnn_v2`) | 0.6832 | 0.6590 | 0.6702 | 0.6639 | 0.6177 |
| Tek Model + TTA | 0.6936 | **0.6718** | 0.6797 | 0.6749 | 0.6302 |
| 3'lü Ensemble | 0.7034 | 0.6578 | 0.6969 | 0.6707 | 0.6434 |
| **3'lü Ensemble + TTA** | **0.7079** | 0.6643 | **0.6999** | **0.6761** | **0.6485** |

### 3. Sınıf Bazlı Performans (`kendi_cnn_v2`)

| Duygu | Precision | Recall | F1-Score | Specificity | Destek (Test) |
|---|---:|---:|---:|---:|---:|
| **Mutlu** | 0.9082 | 0.8703 | **0.8889** | 0.9711 | 1.774 |
| **Şaşkın** | 0.8056 | 0.8580 | **0.8310** | 0.9729 | 831 |
| **Nötr** | 0.6262 | 0.7283 | **0.6734** | 0.9098 | 1.233 |
| **Kızgın** | 0.6366 | 0.6472 | **0.6418** | 0.9431 | 958 |
| **Üzgün** | 0.6050 | 0.5613 | **0.5824** | 0.9229 | 1.247 |
| **Korku** | 0.6188 | 0.5137 | **0.5614** | 0.9474 | 1.024 |
| **İğrenme** | 0.4494 | 0.7207 | **0.5536** | 0.9861 | 111 |

---

## Görsel Analizler (`kendi_cnn_v2`)

### Karışıklık Matrisi (Confusion Matrix)
<p align="center">
  <img src="outputs/kendi_cnn_v2/rapor/confusion_matrix.png" alt="Karışıklık Matrisi (Ham ve Normalize)" width="92%">
</p>

### ROC ve Precision-Recall Eğrileri (One-vs-Rest)
<table>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/kendi_cnn_v2/rapor/roc_curves.png" alt="ROC Eğrileri"><br>
      <sub><b>Sınıf Bazında ROC Eğrileri (Makro AUC = 0.9149)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="outputs/kendi_cnn_v2/rapor/pr_curves.png" alt="Precision-Recall Eğrileri"><br>
      <sub><b>Sınıf Bazında Precision-Recall Eğrileri</b></sub>
    </td>
  </tr>
</table>

### Eğitim Eğrileri ve 5-Katlı Çapraz Doğrulama Dağılımı
<table>
  <tr>
    <td align="center" width="55%">
      <img src="outputs/kendi_cnn_v2/rapor/training_curves.png" alt="Eğitim ve Doğrulama Eğrileri"><br>
      <sub><b>Eğitim / Doğrulama Kayıp ve Doğruluk Eğrileri (60 Epoch)</b></sub>
    </td>
    <td align="center" width="45%">
      <img src="outputs/kendi_cnn_v2/rapor/cv_boxplot.png" alt="5-Katlı CV Kutu Grafiği"><br>
      <sub><b>5-Katlı CV: <code>kendi_cnn_v2</code> vs <code>baseline</code></b></sub>
    </td>
  </tr>
</table>

---

## Gradio Web Arayüzü & Açıklanabilirlik Özellikleri

<p align="center">
  <img src="assets/ui_preview.png" alt="Gradio 3 Sekmeli Arayüz Önizlemesi" width="95%">
</p>

[`app.py`](app.py) üç sekmeden oluşan etkileşimli bir arayüz sunar:

- **🖼️ Görsel / Fotoğraf:**
  - Dosya yükleme, sürükle-bırak, panodan yapıştırma, web kamerası veya URL (`data:image/...` ve HTML sayfalardan `og:image` ayıklama) desteği.
  - **OpenCV YuNet** (5 yüz işaretiyle) veya **Haar Cascade** yüz tespiti (en fazla 8 yüz) ve göz eğimine göre otomatik **yüz hizalama** (`2° < |eğim| ≤ 35°`).
  - **Etkileşimli Ensemble Grad-CAM:** Topluluktaki 3 üyenin son evrişim bloklarından hesaplanan ortalama ısı haritası; kullanıcı açılır menüden incelediği yüzü ve hedef duyguyu anlık değiştirebilir.
  - Seçilebilir kararsızlık uyarı eşiği (`0.30 – 0.90`, varsayılan `0.50`).
- **🎬 Video Analizi:**
  - Yüklenen veya kameradan kaydedilen videoyu ayarlanabilir örnekleme hızında (`0.5 – 5.0 kare/sn`) tarar.
  - Tüm video boyunca 7 duygunun olasılık değişimini gösteren **duygu zaman çizelgesi + baskın duygu şeridi**, dağılım tablosu ve her duygu için en yüksek güvenli karelerden oluşan galeri üretir.
- **📹 Canlı Kamera (Akış):**
  - Web kamerasından gerçek zamanlı kare akışı (`stream_every=0.5`), CPU için opsiyonel hızlı mod (TTA kapalı) ve son 30 saniyelik canlı duygu grafiği.

---

## Kurulum ve Kullanım

### 1. Ortamı Hazırlama
Depoyu klonlayın (veya GitHub üzerinden **Code → Download ZIP** ile indirin):

```bash
git clone https://github.com/kckaratass/duygu-tanima-sonuclar.git
cd duygu-tanima-sonuclar
```

Sanal ortam oluşturup bağımlılıkları yükleyin:

<details open>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

</details>

<details>
<summary><b>Linux / macOS</b></summary>

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

</details>

### 2. Gradio Arayüzünü Başlatma
Varsayılan olarak `outputs/kendi_cnn_v2/model.pt` yüklenir ve tarayıcıda `http://127.0.0.1:7860` açılır:

```bash
python app.py
```

İsteğe bağlı parametreler:
```bash
# Baseline modeliyle çalıştırmak için:
python app.py --model outputs/baseline/model.pt

# Geçici herkese açık Gradio paylaşım bağlantısı oluşturmak için:
python app.py --share
```

### 3. Değerlendirme Raporlarını Yeniden Üretme
Kayıtlı tahminlerden (`test_predictions.npz`, `cv_results.json`, `history_final.json`) tüm metrikleri, istatistiksel testleri ve grafikleri yeniden oluşturmak için:

```bash
python evaluate.py --out outputs --arch kendi_cnn_v2 --compare baseline
```

---

## Proje Yapısı

```text
duygu_tanima_sonuclar/
├── app.py                              # 3 sekmeli Gradio web arayüzü (Görsel, Video, Canlı Akış)
├── evaluate.py                         # Metrik, bootstrap GA, McNemar, t-test ve grafik üreteci
├── requirements.txt                    # Python bağımlılıkları
├── assets/
│   ├── face_detection_yunet_2023mar.onnx  # OpenCV YuNet yüz ve landmark tespit modeli
│   └── ui_preview.png                  # Gradio arayüz önizleme ekran görüntüsü
├── src/
│   ├── data.py                         # FER2013 veri yükleme, artırma ve Türkçe sınıf adları
│   ├── explain.py                      # Ensemble Grad-CAM ve ısı haritası bindirme yardımcıları
│   ├── face.py                         # YuNet / Haar Cascade yüz tespiti ve göz hizalama
│   ├── model.py                        # KendiCNN, BaselineCNN, ResBlock ve Ensemble sınıfları
│   └── video.py                        # Video duygu zaman çizelgesi analizi ve canlı akış grafikleri
└── outputs/
    ├── baseline/                       # Sade CNN ağırlıkları, CV geçmişi ve raporları
    │   ├── model.pt
    │   ├── ablation.json / cv_results.json / meta.json / test_predictions.npz
    │   └── rapor/                      # rapor.md, metrics.json, per_class.csv ve PNG grafikler
    └── kendi_cnn_v2/                   # 3'lü Ensemble KendiCNN v2 ağırlıkları ve raporları
        ├── model.pt                    # 3 model ağırlığı + normalizasyon istatistikleri
        ├── ablation.json / cv_results.json / meta.json / test_predictions.npz
        └── rapor/                      # rapor.md, metrics.json, per_class.csv ve PNG grafikler
```
