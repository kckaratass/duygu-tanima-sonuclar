"""Orijinal akademik posterin formatını birebir koruyarak yalnızca değişen alanları günceller.

Orijinal PDF (1684.08 x 2383.92 pt, A1) vektörel olarak korunur; BAİBÜ logosu, QR kodu,
gerçek FER2013 yüz fotoğrafları, mimari diyagram, eğitim eğrileri ve Grad-CAM/hata analizi
görsellerine hiç dokunulmaz. Yalnızca güncel metrikler, karışıklık matrisi, ablasyon,
karşılaştırma tablosu, ilgili metinler ve yeni Gradio arayüz ekran görüntüsü şeffaf bir
vektörel katman (overlay) olarak üzerine birleştirilir.
"""
import argparse
import base64
import html
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, NameObject
import pypdfium2
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.calibration import apply_prior_restoration, compute_train_prior
from src.data import TR_NAMES

OUT_DIR = Path(__file__).resolve().parent
OV_HTML = OUT_DIR / "_overlay_tmp.html"
OV_PDF = OUT_DIR / "_overlay_tmp.pdf"
PDF_PATH = OUT_DIR / "poster.pdf"
PNG_PATH = OUT_DIR / "poster.png"

DEFAULT_ORIG = Path(
    r"C:\Users\kadir\.gemini\antigravity\brain\dec2a52f-f84f-44bf-8af5-06440c4d1f55"
    r"\.user_uploaded\media_1797527676834_f4a49b39.pdf"
)

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

# Orijinal PDF'ten çıkarılan birebir karışıklık matrisi hücre koordinatları (pt)
CM_X0 = [1178.2, 1237.5, 1309.5, 1366.5, 1421.2, 1467.7, 1528.5, 1590.0]
CM_X1 = [1235.2, 1307.2, 1364.2, 1419.0, 1465.5, 1526.2, 1587.7, 1626.0]
CM_Y0 = [1073.2, 1107.0, 1140.0, 1173.7, 1206.7, 1240.5, 1274.2]
CM_Y1 = [1104.7, 1137.7, 1171.5, 1204.5, 1238.2, 1272.0, 1305.0]

SEC12_BOXES = [
    (1113.0, 1211.2, "1", "Görsel, URL,<br>video, canlı"),
    (1217.2, 1315.5, "2", "YuNet + göz<br>hizalama"),
    (1321.5, 1419.7, "3", "48×48 gri"),
    (1425.7, 1524.0, "4", "Ensemble +<br>TTA + Bayes"),
    (1530.0, 1628.2, "5", "Ensemble<br>Grad-CAM"),
]


def _tr(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def _img_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _strip_fullpage_white_bg(page, reader, w_pt: float, h_pt: float) -> None:
    """Chrome'un PDF overlay'e eklediği tam sayfa beyaz arka plan dikdörtgenini kaldırır."""
    cs = ContentStream(page.get_contents(), reader)
    new_ops = []
    fill_white = False
    i = 0
    ops_list = cs.operations
    while i < len(ops_list):
        ops, op = ops_list[i]
        if op == b"rg" and len(ops) == 3:
            fill_white = all(float(v) >= 0.99 for v in ops)
            new_ops.append((ops, op))
            i += 1
        elif op == b"g" and len(ops) == 1:
            fill_white = float(ops[0]) >= 0.99
            new_ops.append((ops, op))
            i += 1
        elif op == b"re" and i + 1 < len(ops_list) and ops_list[i + 1][1] in (b"f", b"f*"):
            x, y, rw, rh = [float(v) for v in ops]
            if fill_white and abs(rw) >= w_pt * 0.95 and abs(rh) >= h_pt * 0.95:
                i += 2  # Tam sayfa beyaz dolguyu atla
                continue
            new_ops.append((ops, op))
            i += 1
        else:
            new_ops.append((ops, op))
            i += 1
    cs.operations = new_ops
    page[NameObject("/Contents")] = cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_ORIG), help="Orijinal poster PDF yolu")
    args = ap.parse_args()
    src_pdf = Path(args.src)
    if not src_pdf.exists():
        raise FileNotFoundError(f"Orijinal poster PDF bulunamadı: {src_pdf}")

    meta = json.load(open(ROOT / "outputs" / "kendi_cnn_v2" / "meta.json", encoding="utf-8"))
    metrics = json.load(open(ROOT / "outputs" / "kendi_cnn_v2" / "rapor" / "metrics.json", encoding="utf-8"))
    ablation = json.load(open(ROOT / "outputs" / "kendi_cnn_v2" / "ablation.json", encoding="utf-8"))

    t = np.load(ROOT / "outputs" / "kendi_cnn_v2" / "test_predictions.npz")
    y_true, y_prob = t["y_true"], t["y_prob"]
    classes = meta["classes"]
    prior = compute_train_prior(meta, classes, y_test=y_true)
    y_prob_cal = apply_prior_restoration(y_prob, prior, tau=1.0)
    y_pred_cal = y_prob_cal.argmax(1)

    n_test = int(meta["n_test"])
    n_ok_cal = int((y_pred_cal == y_true).sum())
    cm = confusion_matrix(y_true, y_pred_cal, labels=range(len(classes)))
    cm_pct = np.round(cm / cm.sum(1, keepdims=True) * 100).astype(int)
    f1s = f1_score(y_true, y_pred_cal, average=None)

    tm = metrics["test"]
    traw = metrics["test_raw"]
    ci = metrics["test_ci95_bootstrap"]
    base_cal = metrics["comparison"]["model_b_test"]
    base_raw = metrics["comparison"]["model_b_test_raw"]

    # Karışıklık matrisi 56 hücre (7x7 + F1 sütunu)
    cm_cells_html = []
    for i in range(7):
        y0, y1 = CM_Y0[i], CM_Y1[i]
        ch = y1 - y0
        for j in range(7):
            x0, x1 = CM_X0[j], CM_X1[j]
            cw = x1 - x0
            val = int(cm_pct[i, j])
            if i == j:
                a = 0.28 + 0.72 * (val / 100.0)
                r = round(27 * a + 255 * (1 - a))
                g = round(47 * a + 255 * (1 - a))
                b = round(110 * a + 255 * (1 - a))
                fg = "#ffffff" if a > 0.55 else "#1b2f6e"
                fw = "700"
            else:
                a = min(0.50, val / 32.0) * 0.45 if val > 0 else 0.0
                r = round(27 * a + 247 * (1 - a)) if val > 0 else 248
                g = round(47 * a + 249 * (1 - a)) if val > 0 else 250
                b = round(110 * a + 252 * (1 - a)) if val > 0 else 252
                fg = "#1e293b"
                fw = "500"
            cm_cells_html.append(
                f'<div class="cm-cell" style="left:{x0}pt;top:{y0}pt;width:{cw}pt;height:{ch}pt;'
                f'background:rgb({r},{g},{b});color:{fg};font-weight:{fw};">{val}</div>'
            )
        # F1 sütunu
        fx0, fx1 = CM_X0[7], CM_X1[7]
        f1_col = "#c96228" if f1s[i] >= 0.75 else "#1b2f6e"
        cm_cells_html.append(
            f'<div class="cm-cell cm-f1" style="left:{fx0}pt;top:{y0}pt;width:{fx1-fx0}pt;height:{ch}pt;'
            f'color:{f1_col};">{_tr(float(f1s[i]), 2)}</div>'
        )

    # Ablasyon 7 bar (x=[584..1058], y=[1354..1542])
    ab_steps = [
        ("Sade CNN", base_raw["accuracy"] * 100, "#b7c0d3"),
        ("DuyguNet v1", 67.1, "#7f9fd0"),
        ("v2 (geniş + derin)", ablation["tek_model"]["accuracy"] * 100, "#7f9fd0"),
        ("+ TTA", ablation["tek_model+TTA"]["accuracy"] * 100, "#7f9fd0"),
        ("+ 3 model topluluk", ablation["ensemble3"]["accuracy"] * 100, "#7f9fd0"),
        ("+ topluluk ve TTA", ablation["ensemble3+TTA"]["accuracy"] * 100, "#4f77b8"),
        ("+ Bayes (τ=1,0)", tm["accuracy"] * 100, "#e0703a"),
    ]
    ab_rows = []
    for lbl, pct, col in ab_steps:
        fill_w = max(8.0, min(100.0, (pct - 55.0) / 17.5 * 100.0))
        is_last = lbl.startswith("+ Bayes")
        cls_extra = " ab-last" if is_last else ""
        ab_rows.append(
            f'<div class="ab-row{cls_extra}">'
            f'<span class="ab-lbl">{html.escape(lbl)}</span>'
            f'<div class="ab-track"><div class="ab-fill" style="width:{fill_w:.1f}%;background:{col};"></div></div>'
            f'<span class="ab-val">%{_tr(pct, 1)}</span>'
            '</div>'
        )

    sec12_steps_html = ""
    for x0, x1, num, txt in SEC12_BOXES:
        sec12_steps_html += (
            f'<div class="s12-step" style="left:{x0}pt;top:2163pt;width:{x1-x0}pt;height:65.2pt;">'
            f'<div class="s12-num">{num}</div>'
            f'<div class="s12-txt">{txt}</div>'
            '</div>'
        )

    ui_uri = _img_uri(ROOT / "assets" / "ui_preview.png")

    orig_reader = PdfReader(str(src_pdf))
    orig_page = orig_reader.pages[0]
    w_pt = float(orig_page.mediabox.width)
    h_pt = float(orig_page.mediabox.height)

    overlay_html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<style>
@page {{
    size: {w_pt}pt {h_pt}pt;
    margin: 0;
}}
* {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
}}
html, body {{
    margin: 0;
    padding: 0;
    width: {w_pt}pt;
    height: {h_pt}pt;
    overflow: hidden;
    background: transparent !important;
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
    color: #1e293b;
}}
.patch {{
    position: absolute;
    background: #ffffff;
}}

/* 1. KPI Header & Tiles */
.kpi-cap {{
    left: 1054pt; top: 280pt; width: 578pt; height: 56pt;
    font-size: 16.5pt; line-height: 1.38; color: #334155;
    display: flex; align-items: center;
}}
.kpi-cap b.amb {{ color: #d4652f; font-weight: 700; }}
.kpi-tile {{
    position: absolute;
    border-radius: 10pt;
    padding: 13pt 16pt;
    display: flex;
    flex-direction: column;
    justify-content: center;
}}
.kpi-tile.navy {{ background: #1b2f6e; color: #ffffff; }}
.kpi-tile.ice {{ background: #eaf0fa; color: #1b2f6e; }}
.kpi-num {{ font-size: 38pt; font-weight: 800; line-height: 1.02; letter-spacing: -0.02em; }}
.kpi-lbl {{ font-size: 15.5pt; font-weight: 700; margin-top: 4pt; }}
.kpi-tile.ice .kpi-lbl {{ color: #1b2f6e; }}
.kpi-sub {{ font-size: 11.5pt; margin-top: 2pt; color: #64748b; }}
.kpi-tile.navy .kpi-sub {{ color: #cbd5e1; }}

/* 2. Sec 4 Step 4 */
.s4-patch {{
    left: 91pt; top: 1844pt; width: 446pt; height: 64pt;
    display: flex; flex-direction: column; justify-content: center;
}}
.s4-t {{ font-size: 15pt; font-weight: 700; color: #0f172a; line-height: 1.25; }}
.s4-s {{ font-size: 13.5pt; color: #475569; line-height: 1.3; margin-top: 2pt; }}

/* 3. Sec 6 Ablation */
.s6-patch {{
    left: 580pt; top: 1352pt; width: 484pt; height: 230pt;
}}
.ab-row {{
    display: grid;
    grid-template-columns: 168pt 1fr 56pt;
    align-items: center;
    gap: 8pt;
    margin-bottom: 4.5pt;
    font-size: 14pt;
    color: #1e293b;
}}
.ab-row.ab-last {{ font-weight: 700; color: #102a5c; }}
.ab-track {{
    height: 19.5pt;
    background: #edf0f6;
    border-radius: 3pt;
    overflow: hidden;
}}
.ab-fill {{ height: 100%; border-radius: 3pt; }}
.ab-val {{ text-align: right; font-weight: 700; font-size: 14pt; font-variant-numeric: tabular-nums; }}
.ab-note {{
    margin-top: 7pt;
    font-size: 12.2pt;
    line-height: 1.34;
    color: #64748b;
}}

/* 4. Sec 7 Comparison */
.s7-patch {{
    left: 580pt; top: 1660pt; width: 484pt; height: 292pt;
}}
table.cmp {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13.5pt;
    margin-bottom: 10pt;
    font-variant-numeric: tabular-nums;
}}
table.cmp th {{
    text-align: left;
    font-size: 10.5pt;
    font-weight: 700;
    color: #64748b;
    letter-spacing: 0.04em;
    padding: 4pt 4pt;
    border-bottom: 1.5pt solid #1b2f6e;
}}
table.cmp td {{
    padding: 5.5pt 4pt;
    border-bottom: 1pt solid #e2e8f0;
    color: #1e293b;
}}
table.cmp tr.hi td {{ background: #eaf0fa; font-weight: 700; color: #1b2f6e; }}
table.cmp .r {{ text-align: right; }}
.s7-note {{ font-size: 12pt; color: #64748b; margin-top: 2pt; }}

/* 5. Sec 8 Confusion Matrix cells & caption */
.cm-cell {{
    position: absolute;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 14pt;
    font-variant-numeric: tabular-nums;
}}
.cm-f1 {{
    background: #ffffff;
    font-weight: 700;
    font-size: 13pt;
}}
.cm-cap {{
    left: 1110pt; top: 1310pt; width: 522pt; height: 48pt;
    font-size: 12.2pt; line-height: 1.38; color: #64748b;
}}

/* 6. Sec 10 2nd bullet */
.s10-b2 {{
    left: 614pt; top: 2262pt; width: 450pt; height: 58pt;
    font-size: 14.5pt; line-height: 1.32; color: #1e293b;
}}

/* 7. Sec 11 bullets 1 & 3 */
.s11-b1 {{
    left: 86pt; top: 2054pt; width: 448pt; height: 54pt;
    font-size: 14.5pt; line-height: 1.34; color: #1e293b;
}}
.s11-b3 {{
    left: 86pt; top: 2154pt; width: 448pt; height: 56pt;
    font-size: 14.2pt; line-height: 1.32; color: #1e293b;
}}
.s11-b1 b.amb, .s11-b3 b.amb {{ color: #d4652f; font-weight: 700; }}

/* 8. Sec 12 UI screenshot & 5 step boxes */
.s12-img-wrap {{
    position: absolute;
    left: 1112pt; top: 1864pt; width: 517pt; height: 291pt;
    background: #f6f6f4;
    border: 1pt solid #cbd5e1;
    border-radius: 6pt;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
}}
.s12-img-wrap img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
}}
.s12-step {{
    position: absolute;
    background: #eaf0fa;
    border-radius: 6pt;
    padding: 7pt 5pt;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
}}
.s12-num {{
    font-size: 13pt;
    font-weight: 800;
    color: #1b2f6e;
    margin-bottom: 3pt;
}}
.s12-txt {{
    font-size: 10.5pt;
    font-weight: 600;
    line-height: 1.22;
    color: #334155;
}}

/* 9. Footer */
.ftr-patch {{
    position: absolute;
    left: 1170pt; top: 2340pt; width: 482pt; height: 28pt;
    background: #eef1f7;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    font-size: 12pt;
    color: #64748b;
}}
</style>
</head>
<body>

  <!-- 1. KPI Header & Tiles -->
  <div class="patch kpi-cap">
    <div>Model, eğitimde hiç görmediği <b class="amb">{f'{n_test:,}'.replace(',', '.')}</b> yüzün <b class="amb">{f'{n_ok_cal:,}'.replace(',', '.')}</b>’inde duyguyu doğru buldu.</div>
  </div>
  <div class="kpi-tile navy" style="left:1057.5pt;top:342.7pt;width:279.7pt;height:111.0pt;">
    <div class="kpi-num">%{_tr(tm['accuracy']*100, 1)}</div>
    <div class="kpi-lbl">Doğruluk</div>
    <div class="kpi-sub">%95 GA: {_tr(ci['accuracy'][0]*100, 1)} – {_tr(ci['accuracy'][1]*100, 1)}</div>
  </div>
  <div class="kpi-tile ice" style="left:1348.5pt;top:342.7pt;width:279.8pt;height:111.0pt;">
    <div class="kpi-num">{_tr(tm['f1_macro'], 3)}</div>
    <div class="kpi-lbl">Makro F1</div>
    <div class="kpi-sub">%95 GA: {_tr(ci['f1_macro'][0], 3)} – {_tr(ci['f1_macro'][1], 3)}</div>
  </div>
  <div class="kpi-tile ice" style="left:1057.5pt;top:465.0pt;width:279.7pt;height:111.0pt;">
    <div class="kpi-num">{_tr(tm['mcc'], 3)}</div>
    <div class="kpi-lbl">MCC</div>
    <div class="kpi-sub">%95 GA: {_tr(ci['mcc'][0], 3)} – {_tr(ci['mcc'][1], 3)}</div>
  </div>
  <div class="kpi-tile ice" style="left:1348.5pt;top:465.0pt;width:279.8pt;height:111.0pt;">
    <div class="kpi-num">{_tr(tm['roc_auc_ovr_macro'], 3)}</div>
    <div class="kpi-lbl">ROC-AUC</div>
    <div class="kpi-sub">Top-2: %{_tr(tm['top2_accuracy']*100, 1)} · Log-Loss: {_tr(tm['log_loss'], 3)}</div>
  </div>

  <!-- 2. Sec 4 Step 4 -->
  <div class="patch s4-patch">
    <div class="s4-t">Topluluk + TTA + Bayes</div>
    <div class="s4-s">3 model ortalaması, yatay TTA ve önsel düzeltme (τ=1,0)</div>
  </div>

  <!-- 3. Sec 6 Ablation -->
  <div class="patch s6-patch">
    {''.join(ab_rows)}
    <div class="ab-note">Aynı test kümesinde doğruluk. Bayes önsel düzeltmesi doğruluğu %71,3’e, Makro F1’i +2,9 puan (0,676 → 0,705) taşır.</div>
  </div>

  <!-- 4. Sec 7 Comparison -->
  <div class="patch s7-patch">
    <table class="cmp">
      <thead><tr><th>MODEL</th><th class="r">PARAM.</th><th class="r">DOĞR.</th><th class="r">F1</th><th class="r">MCC</th><th class="r">AUC</th></tr></thead>
      <tbody>
        <tr><td>Sade CNN (Bayes)</td><td class="r">0,2 M</td><td class="r">{_tr(base_cal['accuracy'],3)}</td><td class="r">{_tr(base_cal['f1_macro'],3)}</td><td class="r">{_tr(base_cal['mcc'],3)}</td><td class="r">{_tr(base_cal['roc_auc_ovr_macro'],3)}</td></tr>
        <tr><td>DuyguNet v1 (ham)</td><td class="r">2,4 M</td><td class="r">0,671</td><td class="r">0,640</td><td class="r">0,605</td><td class="r">0,903</td></tr>
        <tr><td>DuyguNet v2 (ham)</td><td class="r">3×8,7 M</td><td class="r">{_tr(traw['accuracy'],3)}</td><td class="r">{_tr(traw['f1_macro'],3)}</td><td class="r">{_tr(traw['mcc'],3)}</td><td class="r">{_tr(traw['roc_auc_ovr_macro'],3)}</td></tr>
        <tr class="hi"><td>DuyguNet v2 + Bayes</td><td class="r">3×8,7 M</td><td class="r">{_tr(tm['accuracy'],3)}</td><td class="r">{_tr(tm['f1_macro'],3)}</td><td class="r">{_tr(tm['mcc'],3)}</td><td class="r">{_tr(tm['roc_auc_ovr_macro'],3)}</td></tr>
      </tbody>
    </table>
    <table class="cmp" style="margin-bottom:4pt;">
      <thead><tr><th>TEST</th><th>KARŞILAŞTIRMA</th><th class="r">P</th></tr></thead>
      <tbody>
        <tr><td>McNemar (Bayes)</td><td>v2 – sade CNN (941 / 400)</td><td class="r"><b>3,3 × 10⁻⁴⁹</b></td></tr>
        <tr><td>McNemar (ham)</td><td>v2 – sade CNN (1083 / 395)</td><td class="r">2,0 × 10⁻⁷¹</td></tr>
        <tr><td>Eşl. t (5 kat F1)</td><td>v2 – sade CNN</td><td class="r"><b>1,5 × 10⁻⁶</b></td></tr>
      </tbody>
    </table>
    <div class="s7-note">Tüm farklar α = 0,05’te anlamlı. Cohen κ = {_tr(tm['cohen_kappa'],3)}. Ham sade CNN: 0,612.</div>
  </div>

  <!-- 5. Sec 8 Confusion Matrix cells & caption -->
  {''.join(cm_cells_html)}
  <div class="patch cm-cap">
    Satır gerçek, sütun tahmin; köşegen = duyarlılık; son sütun sınıf F1 skoru (Bayes kalibreli). En sık karışan: Üzgün→Nötr %20, İğrenme→Kızgın %19, Korku→Üzgün %18.
  </div>

  <!-- 6. Sec 10 2nd bullet -->
  <div class="patch s10-b2">
    Bayes düzeltmesiyle <b>İğrenme</b> kesinliği 0,45 → 0,92, F1 0,55 → 0,76 oldu (az örnek yanlılığı giderildi).
  </div>

  <!-- 7. Sec 11 bullets 1 & 3 -->
  <div class="patch s11-b1">
    Sıfırdan yazılan CNN 7 duyguyu <b>%71,3</b> doğrulukla tanıdı; sade CNN’e göre <b class="amb">+7,5 puan</b> (ham +9,6), anlamlı.
  </div>
  <div class="patch s11-b3">
    <b>Yeni:</b> YuNet + göz hizalama, Ensemble Grad-CAM, video/canlı akış. Gelecek: mixup, AffectNet.
  </div>

  <!-- 8. Sec 12 UI screenshot & 5 step boxes -->
  <div class="s12-img-wrap">
    <img src="{ui_uri}" alt="Güncel Gradio Arayüzü">
  </div>
  {sec12_steps_html}

  <!-- 9. Footer -->
  <div class="ftr-patch">PyTorch · scikit-learn · OpenCV YuNet · Gradio · 17 Aralık 2026</div>

</body>
</html>
"""
    OV_HTML.write_text(overlay_html, encoding="utf-8")

    chrome = next((c for c in CHROME_CANDIDATES if c.exists()), None)
    if chrome is None:
        raise FileNotFoundError("Chrome veya Edge bulunamadı.")

    try:
        subprocess.run(
            [
                str(chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--default-background-color=00000000",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OV_PDF}",
                OV_HTML.resolve().as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        ov_reader = PdfReader(str(OV_PDF))
        ov_page = ov_reader.pages[0]
        _strip_fullpage_white_bg(ov_page, ov_reader, w_pt, h_pt)

        writer = PdfWriter(clone_from=str(src_pdf))
        writer.pages[0].merge_page(ov_page, over=True)
        with open(PDF_PATH, "wb") as f:
            writer.write(f)

        # Render PNG preview of the final merged PDF via pypdfium2
        pdf_doc = pypdfium2.PdfDocument(str(PDF_PATH))
        try:
            pil_img = pdf_doc[0].render(scale=1).to_pil()
            pil_img.save(PNG_PATH, format="PNG", optimize=True)
        finally:
            pdf_doc.close()
    finally:
        for tmp in (OV_HTML, OV_PDF):
            if tmp.exists():
                tmp.unlink()

    print(f"MERGED POSTER OK: pdf={PDF_PATH.stat().st_size} bytes, png={PNG_PATH.stat().st_size} bytes, size={w_pt:.1f}x{h_pt:.1f}pt")


if __name__ == "__main__":
    main()
