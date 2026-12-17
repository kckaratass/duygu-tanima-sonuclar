"""Değerlendirme raporu: metrikler, istatistiksel analiz ve grafikler.

Kullanım:
  python evaluate.py --out outputs --arch kendi_cnn [--compare baseline]

Üretilenler (outputs/<arch>/rapor/ altında):
  - metrics.json              : tüm metrikler + %95 bootstrap güven aralıkları
  - per_class.csv             : sınıf bazında precision / recall / F1 / destek
  - confusion_matrix.png      : ham ve normalize karışıklık matrisi
  - roc_curves.png            : sınıf bazında ROC eğrileri (One-vs-Rest) ve AUC
  - pr_curves.png             : precision-recall eğrileri
  - training_curves.png       : kayıp / doğruluk eğrileri (aşırı öğrenme kontrolü)
  - cv_boxplot.png            : çapraz doğrulama katlarının metrik dağılımı
  - rapor.md                  : hepsinin Türkçe özet tablosu
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, auc, average_precision_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score, confusion_matrix, f1_score,
                             log_loss, matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve, top_k_accuracy_score)
from sklearn.preprocessing import label_binarize

from src.calibration import apply_prior_restoration, compute_train_prior
from src.data import TR_NAMES

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def all_metrics(y, p, prob, n_classes):
    m = {
        "accuracy": accuracy_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, p),
        "precision_macro": precision_score(y, p, average="macro", zero_division=0),
        "recall_macro": recall_score(y, p, average="macro", zero_division=0),
        "f1_macro": f1_score(y, p, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, p, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y, p),
        "cohen_kappa": cohen_kappa_score(y, p),
    }
    if prob is not None:
        labels = list(range(n_classes))
        m["roc_auc_ovr_macro"] = roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=labels)
        m["log_loss"] = log_loss(y, prob, labels=labels)
        if n_classes > 2:
            m["top2_accuracy"] = top_k_accuracy_score(y, prob, k=2, labels=labels)
    return m


def bootstrap_ci(y, p, prob, n_classes, n_boot=1000, seed=0):
    """Test kümesinden yerine koyarak örnekleme ile %95 güven aralığı (yüzdelik yöntemi)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "mcc", "cohen_kappa"]
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        mm = all_metrics(y[idx], p[idx], None, n_classes)
        for k in keys:
            samples[k].append(mm[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in samples.items()}


def cv_summary(folds):
    """Katlar üzerinden ortalama ± std ve t-dağılımına dayalı %95 güven aralığı."""
    df = pd.DataFrame(folds).drop(columns=["fold"])
    k = len(df)
    res = {}
    for c in df.columns:
        mu, sd = df[c].mean(), df[c].std(ddof=1)
        h = stats.t.ppf(0.975, k - 1) * sd / np.sqrt(k)
        res[c] = {"mean": mu, "std": sd, "ci95": (mu - h, mu + h)}
    return res, df


def mcnemar(y, p_a, p_b):
    """İki modelin aynı test örneklerindeki hatalarını karşılaştırır (süreklilik düzeltmeli)."""
    a_ok, b_ok = p_a == y, p_b == y
    b = int(np.sum(a_ok & ~b_ok))  # A doğru, B yanlış
    c = int(np.sum(~a_ok & b_ok))  # A yanlış, B doğru
    if b + c == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p_value": 1.0}
    if b + c < 25:  # küçük örneklemde kesin binom testi
        pv = stats.binomtest(min(b, c), b + c, 0.5).pvalue
        return {"b": b, "c": c, "test": "exact binomial", "p_value": float(pv)}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"b": b, "c": c, "test": "chi2 (continuity)", "chi2": chi2, "p_value": float(stats.chi2.sf(chi2, 1))}


def plot_confusion(y, p, classes, path):
    cm = confusion_matrix(y, p, labels=range(len(classes)))
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(6 + len(classes) * 1.2, 2.5 + len(classes) * 0.55))
    for ax, mat, title, fmt in [(axes[0], cm, "Karışıklık matrisi (adet)", "d"),
                                (axes[1], cmn, "Normalize (satır = gerçek sınıf)", ".2f")]:
        ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.set_title(title)
        thr = mat.max() / 2
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        color="white" if mat[i, j] > thr else "#222", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return cm


def plot_roc_pr(y, prob, classes, roc_path, pr_path):
    yb = label_binarize(y, classes=range(len(classes)))
    if yb.shape[1] == 1:
        yb = np.hstack([1 - yb, yb])
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(classes):
        fpr, tpr, _ = roc_curve(yb[:, i], prob[:, i])
        ax.plot(fpr, tpr, lw=1.6, label=f"{c} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
    ax.set(xlabel="Yanlış pozitif oranı (FPR)", ylabel="Doğru pozitif oranı (TPR)", title="ROC eğrileri (One-vs-Rest)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(roc_path); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(classes):
        pr, rc, _ = precision_recall_curve(yb[:, i], prob[:, i])
        ax.plot(rc, pr, lw=1.6, label=f"{c} (AP={average_precision_score(yb[:, i], prob[:, i]):.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall eğrileri")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(pr_path); plt.close(fig)


def plot_history(hist_path, path):
    h = pd.DataFrame(json.load(open(hist_path)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(h.epoch, h.train_loss, label="Eğitim"); axes[0].plot(h.epoch, h.val_loss, label="Doğrulama")
    axes[0].set(title="Kayıp (loss)", xlabel="Epoch"); axes[0].legend()
    axes[1].plot(h.epoch, h.train_acc, label="Eğitim"); axes[1].plot(h.epoch, h.val_acc, label="Doğrulama")
    axes[1].plot(h.epoch, h.val_f1, "--", label="Doğrulama makro-F1")
    axes[1].set(title="Doğruluk", xlabel="Epoch"); axes[1].legend()
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_cv(df, path, df_cmp=None, name="kendi_cnn", cmp_name="baseline"):
    cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "mcc"]
    fig, ax = plt.subplots(figsize=(8, 4))
    pos = np.arange(len(cols))
    ax.boxplot([df[c] for c in cols], positions=pos - (0.2 if df_cmp is not None else 0), widths=0.35,
               patch_artist=True, boxprops=dict(facecolor="#8fb8e8"), medianprops=dict(color="#123"))
    if df_cmp is not None:
        ax.boxplot([df_cmp[c] for c in cols], positions=pos + 0.2, widths=0.35, patch_artist=True,
                   boxprops=dict(facecolor="#f2b880"), medianprops=dict(color="#321"))
        ax.legend([plt.Rectangle((0, 0), 1, 1, fc="#8fb8e8"), plt.Rectangle((0, 0), 1, 1, fc="#f2b880")],
                  [name, cmp_name], loc="lower right")
    ax.set_xticks(pos, cols)
    ax.set_title("5-katlı çapraz doğrulama: katlar arası metrik dağılımı")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--arch", default="kendi_cnn")
    ap.add_argument("--compare", default=None, help="karşılaştırılacak ikinci model (örn. baseline)")
    ap.add_argument("--prior-restore", action="store_true",
                    help="Eğitim havuzu önsel dağılımıyla Bayes kalibrasyonu uygular (tau=1.0)")
    args = ap.parse_args()

    d = Path(args.out) / args.arch
    rd = d / "rapor"; rd.mkdir(exist_ok=True)
    meta = json.load(open(d / "meta.json", encoding="utf-8"))
    classes = [TR_NAMES.get(c, c) for c in meta["classes"]]; n = len(classes)
    t = np.load(d / "test_predictions.npz")
    y, p, prob = t["y_true"], t["y_pred"], t["y_prob"]

    m_raw = all_metrics(y, p, prob, n)
    prior = None
    if args.prior_restore:
        prior = compute_train_prior(meta, meta["classes"], y_test=y)
        prob = apply_prior_restoration(prob, prior, tau=1.0)
        p = prob.argmax(axis=1)

    m = all_metrics(y, p, prob, n)
    ci = bootstrap_ci(y, p, prob, n)
    rep = classification_report(y, p, target_names=classes, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(rep).T.loc[classes]
    # Sınıf bazında özgüllük (specificity) = TN / (TN + FP)
    cm = plot_confusion(y, p, classes, rd / "confusion_matrix.png")
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    fp = cm.sum(0) - np.diag(cm)
    per_class["specificity"] = tn / (tn + fp)
    per_class.round(4).to_csv(rd / "per_class.csv")
    plot_roc_pr(y, prob, classes, rd / "roc_curves.png", rd / "pr_curves.png")
    plot_history(d / "history_final.json", rd / "training_curves.png")

    result = {"test": m, "test_ci95_bootstrap": ci, "n_test": int(len(y))}
    if args.prior_restore and prior is not None:
        result["test_raw"] = m_raw
        result["prior_restoration"] = {"enabled": True, "tau": 1.0, "train_prior": prior.tolist()}

    cv_txt = ""
    cv_path = d / "cv_results.json"
    df_cmp = None
    if cv_path.exists():
        cv = json.load(open(cv_path, encoding="utf-8"))
        cvs, df = cv_summary(cv["folds"])
        result["cv"] = cvs
        cv_txt = "\n## 5-katlı çapraz doğrulama (eğitim havuzu)\n\n| Metrik | Ortalama | Std | %95 GA (t) |\n|---|---|---|---|\n"
        for k, v in cvs.items():
            cv_txt += f"| {k} | {v['mean']:.4f} | {v['std']:.4f} | [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}] |\n"

    cmp_txt = ""
    if args.compare:
        d2 = Path(args.out) / args.compare
        t2 = np.load(d2 / "test_predictions.npz")
        y2, p2, prob2 = t2["y_true"], t2["y_pred"], t2["y_prob"]
        m2_raw = all_metrics(y2, p2, prob2, n)
        if args.prior_restore and prior is not None:
            prob2 = apply_prior_restoration(prob2, prior, tau=1.0)
            p2 = prob2.argmax(axis=1)
        m2 = all_metrics(y2, p2, prob2, n)
        mc = mcnemar(y, p, p2)
        result["comparison"] = {"model_b": args.compare, "model_b_test": m2, "mcnemar": mc}
        if args.prior_restore:
            result["comparison"]["model_b_test_raw"] = m2_raw
        cmp_txt = (f"\n## Model karşılaştırması: {args.arch} vs {args.compare}\n\n"
                   f"| Metrik | {args.arch} | {args.compare} |\n|---|---|---|\n")
        for k in ["accuracy", "f1_macro", "mcc", "roc_auc_ovr_macro"]:
            cmp_txt += f"| {k} | {m[k]:.4f} | {m2[k]:.4f} |\n"
        cmp_txt += (f"\n**McNemar testi (test kümesi):** {args.arch} doğru/{args.compare} yanlış = {mc['b']}, "
                    f"tersi = {mc['c']}, p = {mc['p_value']:.4g} "
                    f"({'anlamlı fark, α=0.05' if mc['p_value'] < 0.05 else 'anlamlı fark yok, α=0.05'})\n")
        cv2 = d2 / "cv_results.json"
        if cv_path.exists() and cv2.exists():
            f_a = [f["f1_macro"] for f in json.load(open(cv_path, encoding="utf-8"))["folds"]]
            f_b = [f["f1_macro"] for f in json.load(open(cv2, encoding="utf-8"))["folds"]]
            tt = stats.ttest_rel(f_a, f_b)
            result["comparison"]["paired_ttest_cv_f1"] = {"t": float(tt.statistic), "p_value": float(tt.pvalue)}
            cmp_txt += (f"\n**Eşleştirilmiş t-testi (katlardaki makro-F1):** t = {tt.statistic:.3f}, "
                        f"p = {tt.pvalue:.4g}\n")
            _, df_cmp = cv_summary(json.load(open(cv2, encoding="utf-8"))["folds"])
    if cv_path.exists():
        plot_cv(df, rd / "cv_boxplot.png", df_cmp, args.arch, args.compare or "")

    json.dump(result, open(rd / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)

    prior_txt = ""
    if args.prior_restore and prior is not None:
        prior_txt = (
            "\n### Bayes Önsel Düzeltmesi (Ham vs Kalibre, τ = 1.0)\n\n"
            "> Yalnızca 28.709 görsellik eğitim havuzunun sınıf önsel olasılıkları kullanılmıştır "
            "(test verisinden parametre öğrenilmemiştir).\n\n"
            "| Metrik | Ham Çıktı | Bayes Kalibrasyonlu |\n|---|---|---|\n"
        )
        for k in ["accuracy", "f1_macro", "mcc", "roc_auc_ovr_macro", "log_loss"]:
            prior_txt += f"| {k} | {m_raw[k]:.4f} | {m[k]:.4f} |\n"

    md = [f"# Değerlendirme raporu: {args.arch}\n",
          f"Sınıflar ({n}): {', '.join(classes)}  \nToplam görsel: {meta['n_total']} | "
          f"Eğitim havuzu: {meta['n_trainpool']} | Test: {meta['n_test']}\n",
          "\n## Test kümesi metrikleri\n\n| Metrik | Değer | %95 GA (bootstrap, 1000) |\n|---|---|---|"]
    for k, v in m.items():
        c = ci.get(k)
        md.append(f"| {k} | {v:.4f} | {f'[{c[0]:.4f}, {c[1]:.4f}]' if c else '-'} |")
    if prior_txt:
        md.append(prior_txt)
    md.append("\n## Sınıf bazında\n\n" + per_class.round(4).to_markdown())
    md.append(cv_txt)
    md.append(cmp_txt)
    md.append("\n## Grafikler\n\n![](confusion_matrix.png)\n![](roc_curves.png)\n![](pr_curves.png)\n"
              "![](training_curves.png)\n" + ("![](cv_boxplot.png)\n" if cv_path.exists() else ""))
    (rd / "rapor.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
