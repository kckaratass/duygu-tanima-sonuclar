# Değerlendirme raporu: kendi_cnn_v2

Sınıflar (7): Kızgın, İğrenme, Korku, Mutlu, Nötr, Üzgün, Şaşkın  
Toplam görsel: 35887 | Eğitim havuzu: 28709 | Test: 7178


## Test kümesi metrikleri

| Metrik | Değer | %95 GA (bootstrap, 1000) |
|---|---|---|
| accuracy | 0.7126 | [0.7019, 0.7228] |
| balanced_accuracy | 0.6904 | - |
| precision_macro | 0.7307 | [0.7180, 0.7422] |
| recall_macro | 0.6904 | [0.6751, 0.7059] |
| f1_macro | 0.7054 | [0.6919, 0.7182] |
| f1_weighted | 0.7104 | - |
| mcc | 0.6526 | [0.6398, 0.6645] |
| cohen_kappa | 0.6519 | [0.6390, 0.6638] |
| roc_auc_ovr_macro | 0.9233 | - |
| log_loss | 0.8562 | - |
| top2_accuracy | 0.8562 | - |

### Bayes Önsel Düzeltmesi (Ham vs Kalibre, τ = 1.0)

> Yalnızca 28.709 görsellik eğitim havuzunun sınıf önsel olasılıkları kullanılmıştır (test verisinden parametre öğrenilmemiştir).

| Metrik | Ham Çıktı | Bayes Kalibrasyonlu |
|---|---|---|
| accuracy | 0.7079 | 0.7126 |
| f1_macro | 0.6761 | 0.7054 |
| mcc | 0.6485 | 0.6526 |
| roc_auc_ovr_macro | 0.9149 | 0.9233 |
| log_loss | 1.0218 | 0.8562 |


## Sınıf bazında

|         |   precision |   recall |   f1-score |   support |   specificity |
|:--------|------------:|---------:|-----------:|----------:|--------------:|
| Kızgın  |      0.6523 |   0.6461 |     0.6492 |       958 |        0.9469 |
| İğrenme |      0.9221 |   0.6396 |     0.7553 |       111 |        0.9992 |
| Korku   |      0.6229 |   0.5098 |     0.5607 |      1024 |        0.9487 |
| Mutlu   |      0.8802 |   0.8985 |     0.8893 |      1774 |        0.9598 |
| Nötr    |      0.6197 |   0.7348 |     0.6724 |      1233 |        0.9065 |
| Üzgün   |      0.5889 |   0.5686 |     0.5785 |      1247 |        0.9165 |
| Şaşkın  |      0.8292 |   0.8351 |     0.8321 |       831 |        0.9775 |

## 5-katlı çapraz doğrulama (eğitim havuzu)

| Metrik | Ortalama | Std | %95 GA (t) |
|---|---|---|---|
| accuracy | 0.6382 | 0.0046 | [0.6325, 0.6439] |
| precision_macro | 0.5812 | 0.0048 | [0.5752, 0.5871] |
| recall_macro | 0.6425 | 0.0064 | [0.6345, 0.6505] |
| f1_macro | 0.5920 | 0.0053 | [0.5855, 0.5985] |
| mcc | 0.5669 | 0.0050 | [0.5607, 0.5732] |


## Model karşılaştırması: kendi_cnn_v2 vs baseline

| Metrik | kendi_cnn_v2 | baseline |
|---|---|---|
| accuracy | 0.7126 | 0.6372 |
| f1_macro | 0.7054 | 0.6146 |
| mcc | 0.6526 | 0.5610 |
| roc_auc_ovr_macro | 0.9233 | 0.8952 |

**McNemar testi (test kümesi):** kendi_cnn_v2 doğru/baseline yanlış = 941, tersi = 400, p = 3.256e-49 (anlamlı fark, α=0.05)

**Eşleştirilmiş t-testi (katlardaki makro-F1):** t = 44.804, p = 1.484e-06


## Grafikler

![](confusion_matrix.png)
![](roc_curves.png)
![](pr_curves.png)
![](training_curves.png)
![](cv_boxplot.png)
