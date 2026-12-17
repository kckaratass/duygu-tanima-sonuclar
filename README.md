<div align="center">

# Yüz İfadesinden Duygu Tanıma (FER2013)

**Sıfırdan (From-Scratch) Artık Bağlantılı CNN, İstatistiksel Değerlendirme Hattı ve Grad-CAM Destekli Gradio Arayüzü**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-4%2B-FF7C00?logo=gradio&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-FER2013%20(35.887)-4B8BBE)
![Training](https://img.shields.io/badge/Training-From%20Scratch-2EA44F)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-71.26%25-brightgreen)
![Macro F1](https://img.shields.io/badge/Macro--F1-0.7054-blue)
![ROC AUC](https://img.shields.io/badge/ROC--AUC-0.9233-blueviolet)
![YuNet](https://img.shields.io/badge/Face%20Detection-OpenCV%20YuNet-009688)
![Grad-CAM](https://img.shields.io/badge/Explainability-Ensemble%20Grad--CAM-E65100)
![Modes](https://img.shields.io/badge/UI-Image%20%7C%20Video%20%7C%20Live-673AB7)

</div>

---

## Proje Özeti

Bu proje, **FER2013** veri kümesi üzerinde önceden eğitilmiş hiçbir ağırlık (pretrained weights) kullanılmadan **sıfırdan** eğitilmiş artık bağlantılı evrişimli sinir ağlarını (`KendiCNN` / `KendiCNN v2`), sade bir temel modelle (`BaselineCNN`) yapılan **istatistiksel kıyaslama raporlarını** ve görsel, video ile canlı kamera destekli etkileşimli **Gradio** web arayüzünü içerir.

- **Ana model (`kendi_cnn_v2`):** Farklı rastgele tohumlarla (seed) eğitilmiş **3 modelden oluşan topluluk (Ensemble)** + **yatay çevirme TTA** + sıfır-sızıntılı **Bayes önsel düzeltmesi** ($\tau = 1.0$, yalnızca eğitim havuzu sınıf dağılımıyla) sayesinde `7.178` test görselinde **%71,26** doğruluk, **0,7054** Makro-F1 ve **0,9233** makro ROC-AUC elde eder.
- **İstatistiksel doğrulama:** `evaluate.py` betiği; 1000 örneklemli bootstrap %95 güven aralıkları, sınıf bazlı özgüllük (specificity), **McNemar testi** ve 5-katlı çapraz doğrulama üzerinden **eşleştirilmiş t-testi** üretir.
- **Gelişmiş yüz tespiti & açıklanabilirlik:** **OpenCV YuNet** (yedek: Haar Cascade) ile yüzler ve 5 yüz işareti tespit edilir, göz koordinatlarına göre yüz hizalaması uygulanır ve 3 üyenin tamamından hesaplanan gerçek **Ensemble Grad-CAM** ısı haritasıyla modelin odaklandığı bölge gösterilir.
- **3 sekmeli çok modlu arayüz (`app.py`):** Tek/çoklu fotoğraf analizi, yüklenen videolardan **duygu zaman çizelgesi** çıkarımı ve **canlı web kamerası akışı**.

---

## Çıkarım Akışı (Inference Pipeline)

```mermaid
flowchart LR
    A["Görsel / URL / Video / Canlı Kamera"] --> B["OpenCV YuNet veya Haar Cascade Yüz Tespiti"]
    B --> C["Göz Noktalarına Göre Hizalama + 48×48 Gri Kırpma"]
    C --> D["KendiCNN v2 (3'lü Ensemble + TTA + Bayes Kalibrasyonu)"]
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

> Aşağıdaki kalibreli sonuçlarda test verisine hiçbir parametre uydurulmadan yalnızca 28.709 görsellik eğitim havuzunun sınıf önsel dağılımı ($\tau = 1.0$) Bayes teoremiyle geri uygulanmıştır (ham skorlar: `kendi_cnn_v2` `0.7079`, `baseline` `0.6120`).

| Metrik | `kendi_cnn_v2` (Ensemble + TTA + Bayes) | `kendi_cnn_v2` %95 GA (Bootstrap) | `baseline` (Bayes) |
|---|---:|---|---:|
| **Accuracy** | **0.7126** | `[0.7019, 0.7228]` | 0.6372 |
| **Balanced Accuracy** | **0.6904** | — | 0.5971 |
| **Precision (Macro)** | **0.7307** | `[0.7180, 0.7422]` | 0.6535 |
| **Recall (Macro)** | **0.6904** | `[0.6751, 0.7059]` | 0.5971 |
| **F1-Score (Macro)** | **0.7054** | `[0.6919, 0.7182]` | 0.6146 |
| **F1-Score (Weighted)** | **0.7104** | — | 0.6337 |
| **Matthews Corrcoef (MCC)** | **0.6526** | `[0.6398, 0.6645]` | 0.5610 |
| **Cohen's Kappa** | **0.6519** | `[0.6390, 0.6638]` | 0.5600 |
| **ROC-AUC (OvR Macro)** | **0.9233** | — | 0.8952 |
| **Top-2 Accuracy** | **0.8562** | — | 0.8097 |
| **Log Loss** | **0.8562** | — | 1.0118 |

#### İstatistiksel Anlamlılık Testleri
- **McNemar Testi (Test Kümesi):** `kendi_cnn_v2` doğru / `baseline` yanlış = **941**, tersi = **400** → $p = 3.256 \times 10^{-49}$ ($\alpha = 0.05$ düzeyinde istatistiksel olarak anlamlı üstünlük; ham çıktılarda `1.083 / 395`, $p = 2.027 \times 10^{-71}$).
- **5-Katlı Çapraz Doğrulama (Eğitim Havuzu):** `kendi_cnn_v2` ortalama doğruluk `0.6382 ± 0.0046` (Makro-F1: `0.5920 ± 0.0053`), `baseline` ortalama doğruluk `0.5508 ± 0.0042` (Makro-F1: `0.5006 ± 0.0045`). Katlardaki Makro-F1 için **eşleştirilmiş t-testi:** $t = 44.804,\ p = 1.484 \times 10^{-6}$.

### 2. Bileşen Katkısı (Ablation — `outputs/kendi_cnn_v2/ablation.json` + Kalibrasyon)

| Yapılandırma | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | MCC |
|---|---:|---:|---:|---:|---:|
| Tek Model (`kendi_cnn_v2`) | 0.6832 | 0.6590 | 0.6702 | 0.6639 | 0.6177 |
| Tek Model + TTA | 0.6936 | 0.6718 | 0.6797 | 0.6749 | 0.6302 |
| 3'lü Ensemble | 0.7034 | 0.6578 | 0.6969 | 0.6707 | 0.6434 |
| 3'lü Ensemble + TTA (ham) | 0.7079 | 0.6643 | **0.6999** | 0.6761 | 0.6485 |
| **3'lü Ensemble + TTA + Bayes Önsel Düzeltmesi** | **0.7126** | **0.7307** | 0.6904 | **0.7054** | **0.6526** |

### 3. Sınıf Bazlı Performans (`kendi_cnn_v2`, Bayes Kalibrasyonlu)

| Duygu | Precision | Recall | F1-Score | Specificity | Destek (Test) |
|---|---:|---:|---:|---:|---:|
| **Mutlu** | 0.8802 | 0.8985 | **0.8893** | 0.9598 | 1.774 |
| **Şaşkın** | 0.8292 | 0.8351 | **0.8321** | 0.9775 | 831 |
| **İğrenme** | 0.9221 | 0.6396 | **0.7553** | 0.9992 | 111 |
| **Nötr** | 0.6197 | 0.7348 | **0.6724** | 0.9065 | 1.233 |
| **Kızgın** | 0.6523 | 0.6461 | **0.6492** | 0.9469 | 958 |
| **Üzgün** | 0.5889 | 0.5686 | **0.5785** | 0.9165 | 1.247 |
| **Korku** | 0.6229 | 0.5098 | **0.5607** | 0.9487 | 1.024 |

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

## Akademik Poster

Güncel mimari, Bayes kalibrasyon sonuçları, istatistiksel testler ve çok modlu arayüzü özetleyen tek sayfalık akademik poster ([**PDF olarak indir / aç**](poster/poster.pdf)):

<p align="center">
  <a href="poster/poster.pdf">
    <img src="poster/poster.png" alt="Yüz İfadesinden Duygu Tanıma — Akademik Poster" width="72%">
  </a>
</p>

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
python evaluate.py --out outputs --arch kendi_cnn_v2 --compare baseline --prior-restore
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
├── poster/
│   ├── build_poster.py                 # Verilerden tek sayfalık A1 poster üreteci
│   ├── poster.pdf                      # Baskıya hazır revize akademik poster (PDF)
│   └── poster.png                      # Poster önizleme görseli (PNG)
├── src/
│   ├── calibration.py                  # Sıfır-sızıntılı Bayes önsel düzeltmesi (Prior Restoration)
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
