# Değerlendirme raporu: baseline

Sınıflar (7): Kızgın, İğrenme, Korku, Mutlu, Nötr, Üzgün, Şaşkın  
Toplam görsel: 35887 | Eğitim havuzu: 28709 | Test: 7178


## Test kümesi metrikleri

| Metrik | Değer | %95 GA (bootstrap, 1000) |
|---|---|---|
| accuracy | 0.6120 | [0.6004, 0.6234] |
| balanced_accuracy | 0.6277 | - |
| precision_macro | 0.5627 | [0.5511, 0.5743] |
| recall_macro | 0.6277 | [0.6128, 0.6430] |
| f1_macro | 0.5656 | [0.5533, 0.5780] |
| f1_weighted | 0.6192 | - |
| mcc | 0.5393 | [0.5257, 0.5528] |
| cohen_kappa | 0.5371 | [0.5235, 0.5506] |
| roc_auc_ovr_macro | 0.8920 | - |
| log_loss | 1.1655 | - |
| top2_accuracy | 0.7641 | - |

## Sınıf bazında

|         |   precision |   recall |   f1-score |   support |   specificity |
|:--------|------------:|---------:|-----------:|----------:|--------------:|
| Kızgın  |      0.5284 |   0.5626 |     0.545  |       958 |        0.9227 |
| İğrenme |      0.1851 |   0.7838 |     0.2995 |       111 |        0.9458 |
| Korku   |      0.5101 |   0.3965 |     0.4462 |      1024 |        0.9366 |
| Mutlu   |      0.8896 |   0.7542 |     0.8164 |      1774 |        0.9693 |
| Nötr    |      0.5464 |   0.635  |     0.5874 |      1233 |        0.8907 |
| Üzgün   |      0.5525 |   0.4603 |     0.5022 |      1247 |        0.9216 |
| Şaşkın  |      0.7271 |   0.8014 |     0.7624 |       831 |        0.9606 |

## 5-katlı çapraz doğrulama (eğitim havuzu)

| Metrik | Ortalama | Std | %95 GA (t) |
|---|---|---|---|
| accuracy | 0.5508 | 0.0042 | [0.5455, 0.5561] |
| precision_macro | 0.5171 | 0.0056 | [0.5102, 0.5240] |
| recall_macro | 0.5717 | 0.0083 | [0.5614, 0.5821] |
| f1_macro | 0.5006 | 0.0045 | [0.4949, 0.5062] |
| mcc | 0.4737 | 0.0055 | [0.4670, 0.4805] |



## Grafikler

![](confusion_matrix.png)
![](roc_curves.png)
![](pr_curves.png)
![](training_curves.png)
![](cv_boxplot.png)
