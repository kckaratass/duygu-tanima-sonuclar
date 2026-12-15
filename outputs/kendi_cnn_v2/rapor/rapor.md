# Değerlendirme raporu: kendi_cnn_v2

Sınıflar (7): Kızgın, İğrenme, Korku, Mutlu, Nötr, Üzgün, Şaşkın  
Toplam görsel: 35887 | Eğitim havuzu: 28709 | Test: 7178


## Test kümesi metrikleri

| Metrik | Değer | %95 GA (bootstrap, 1000) |
|---|---|---|
| accuracy | 0.7079 | [0.6971, 0.7183] |
| balanced_accuracy | 0.6999 | - |
| precision_macro | 0.6643 | [0.6505, 0.6779] |
| recall_macro | 0.6999 | [0.6851, 0.7150] |
| f1_macro | 0.6761 | [0.6621, 0.6889] |
| f1_weighted | 0.7070 | - |
| mcc | 0.6485 | [0.6359, 0.6607] |
| cohen_kappa | 0.6478 | [0.6352, 0.6600] |
| roc_auc_ovr_macro | 0.9149 | - |
| log_loss | 1.0218 | - |
| top2_accuracy | 0.7836 | - |

## Sınıf bazında

|         |   precision |   recall |   f1-score |   support |   specificity |
|:--------|------------:|---------:|-----------:|----------:|--------------:|
| Kızgın  |      0.6366 |   0.6472 |     0.6418 |       958 |        0.9431 |
| İğrenme |      0.4494 |   0.7207 |     0.5536 |       111 |        0.9861 |
| Korku   |      0.6188 |   0.5137 |     0.5614 |      1024 |        0.9474 |
| Mutlu   |      0.9082 |   0.8703 |     0.8889 |      1774 |        0.9711 |
| Nötr    |      0.6262 |   0.7283 |     0.6734 |      1233 |        0.9098 |
| Üzgün   |      0.605  |   0.5613 |     0.5824 |      1247 |        0.9229 |
| Şaşkın  |      0.8056 |   0.858  |     0.831  |       831 |        0.9729 |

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
| accuracy | 0.7079 | 0.6120 |
| f1_macro | 0.6761 | 0.5656 |
| mcc | 0.6485 | 0.5393 |
| roc_auc_ovr_macro | 0.9149 | 0.8920 |

**McNemar testi (test kümesi):** kendi_cnn_v2 doğru/baseline yanlış = 1083, tersi = 395, p = 2.027e-71 (anlamlı fark, α=0.05)

**Eşleştirilmiş t-testi (katlardaki makro-F1):** t = 44.804, p = 1.484e-06


## Grafikler

![](confusion_matrix.png)
![](roc_curves.png)
![](pr_curves.png)
![](training_curves.png)
![](cv_boxplot.png)
