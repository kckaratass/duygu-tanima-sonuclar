"""Sınıf ağırlıklı eğitim sonrası sıfır-sızıntılı Bayes önsel düzeltmesi (Prior Restoration).

Ters frekanslı sınıf ağırlıklarıyla eğitilen modeller nadir sınıfları (ör. İğrenme) test
dağılımına kıyasla gereğinden fazla tahmin eder. Eğitim havuzunun sınıf önsel olasılıklarını
(P_train(y)) Bayes teoremiyle geri uygulayarak (P(y|x) ∝ P_bal(y|x) * P_train(y)^tau, tau=1.0)
test verisinden hiçbir parametre öğrenmeden doğruluk ve kalibrasyon iyileştirilir.
"""
import numpy as np

# FER2013 eğitim havuzu (28.709 görsel) sınıf dağılımı
FER2013_TRAIN_COUNTS = {
    "angry": 3995,
    "disgust": 436,
    "fear": 4097,
    "happy": 7215,
    "neutral": 4965,
    "sad": 4830,
    "surprise": 3171,
}


def compute_train_prior(
    meta: dict | None,
    classes: list[str],
    y_test: np.ndarray | None = None,
) -> np.ndarray:
    """Eğitim havuzu sınıf önsel olasılıklarını döndürür (test verisine uydurma yapmaz)."""
    if meta and "train_class_counts" in meta:
        counts = np.array([meta["train_class_counts"][c] for c in classes], dtype=np.float64)
    elif meta and "class_counts" in meta and y_test is not None:
        total = np.array([meta["class_counts"][c] for c in classes], dtype=np.float64)
        test_counts = np.bincount(y_test, minlength=len(classes)).astype(np.float64)
        counts = np.maximum(total - test_counts, 1.0)
    elif all(c in FER2013_TRAIN_COUNTS for c in classes):
        counts = np.array([FER2013_TRAIN_COUNTS[c] for c in classes], dtype=np.float64)
    else:
        counts = np.ones(len(classes), dtype=np.float64)
    return counts / counts.sum()


def apply_prior_restoration(
    prob: np.ndarray,
    prior: np.ndarray,
    tau: float = 1.0,
) -> np.ndarray:
    """Olasılık vektörüne veya matrisine Bayes önsel düzeltmesi uygular."""
    arr = np.asarray(prob)
    adj = arr.astype(np.float64) * (np.asarray(prior, dtype=np.float64) ** float(tau))
    adj /= np.clip(adj.sum(axis=-1, keepdims=True), 1e-12, None)
    return adj.astype(np.float64 if arr.dtype == np.float64 else np.float32)
