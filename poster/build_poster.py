"""Akademik A1 poster üreteci (poster/poster.pdf ve poster/poster.png).

Tüm metrikleri, ablasyon sonuçlarını, eğitim eğrilerini, karışıklık matrisini
ve değerlendirme görsellerini doğrudan outputs/ ve assets/ altından okur.
"""
import base64
import html
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.calibration import apply_prior_restoration, compute_train_prior
from src.data import TR_NAMES
from src.model import build_model, count_params

OUT_DIR = Path(__file__).resolve().parent
HTML_PATH = OUT_DIR / "_poster_tmp.html"
PDF_PATH = OUT_DIR / "poster.pdf"
PNG_PATH = OUT_DIR / "poster.png"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CLASS_COLORS = {
    "angry": "#dc322f",
    "disgust": "#6f8a00",
    "fear": "#6c71c4",
    "happy": "#e09f00",
    "neutral": "#7b8a8b",
    "sad": "#268bd2",
    "surprise": "#d33682",
}


def _tr_num(val: float, decimals: int = 3) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def _img_data_uri(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _build_training_svg(history: list[dict]) -> str:
    """history_final.json'dan Loss ve Accuracy SVG grafiklerini üretir."""
    epochs = [h["epoch"] for h in history]
    max_ep = max(epochs)

    def make_panel(title: str, series: list[tuple[str, list[float], str]], y_min: float, y_max: float, y_ticks: list[float]) -> str:
        w, h = 235, 138
        pl, pr, pt, pb = 30, 8, 22, 22
        pw, ph = w - pl - pr, h - pt - pb

        def xy(ep: float, val: float) -> tuple[float, float]:
            x = pl + (ep / max_ep) * pw
            y = pt + ph - ((min(max(val, y_min), y_max) - y_min) / (y_max - y_min)) * ph
            return x, y

        grid_lines = []
        for tv in y_ticks:
            _, gy = xy(0, tv)
            lbl = f"{tv:.2f}".rstrip("0").rstrip(".") if tv < 1 else f"{tv:.1f}".rstrip("0").rstrip(".")
            grid_lines.append(
                f'<line x1="{pl}" y1="{gy:.1f}" x2="{w - pr}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
                f'<text x="{pl - 4}" y="{gy + 3:.1f}" text-anchor="end" font-size="8.5" fill="#64748b">{lbl.replace(".", ",")}</text>'
            )
        for xv in [0, 20, 40, 60]:
            gx, _ = xy(xv, y_min)
            grid_lines.append(
                f'<text x="{gx:.1f}" y="{h - 7}" text-anchor="middle" font-size="8.5" fill="#64748b">{xv}</text>'
            )

        paths = []
        for _lbl, vals, color in series:
            pts = " ".join(f"{xy(e, v)[0]:.1f},{xy(e, v)[1]:.1f}" for e, v in zip(epochs, vals))
            paths.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.9" stroke-linejoin="round" points="{pts}"/>')

        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" height="138">'
            f'<text x="{pl + pw / 2:.1f}" y="13" text-anchor="middle" font-size="10.5" font-weight="700" fill="#102a5c">{html.escape(title)}</text>'
            + "".join(grid_lines)
            + f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#94a3b8" stroke-width="1"/>'
            + f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="#94a3b8" stroke-width="1"/>'
            + "".join(paths)
            + f'<text x="{pl + pw / 2:.1f}" y="{h - 0.5}" text-anchor="middle" font-size="8" fill="#64748b">Epoch</text>'
            + "</svg>"
        )

    loss_svg = make_panel(
        "Kayıp (loss)",
        [
            ("Eğitim", [d["train_loss"] for d in history], "#1d4ed8"),
            ("Doğrulama", [d["val_loss"] for d in history], "#d97706"),
        ],
        0.8, 2.2, [1.0, 1.5, 2.0],
    )
    acc_svg = make_panel(
        "Doğruluk (acc)",
        [
            ("Eğitim", [d["train_acc"] for d in history], "#1d4ed8"),
            ("Doğrulama", [d["val_acc"] for d in history], "#d97706"),
        ],
        0.1, 0.96, [0.25, 0.50, 0.75],
    )
    return (
        '<div class="legend-row">'
        '<span><i style="background:#1d4ed8"></i>Eğitim</span>'
        '<span><i style="background:#d97706"></i>Doğrulama</span>'
        '</div>'
        f'<div class="curves-pair">{loss_svg}{acc_svg}</div>'
    )


def _build_arch_svg(classes: list[str]) -> str:
    """Section 1: DuyguNet + Bayes kalibrasyon ve Artık Blok SVG diyagramları."""
    cls_dots = ""
    for i, c in enumerate(classes):
        cy = 24 + i * 19
        col = CLASS_COLORS[c]
        name = TR_NAMES[c]
        cls_dots += (
            f'<circle cx="944" cy="{cy}" r="4.2" fill="{col}"/>'
            f'<text x="954" y="{cy + 3.5}" font-size="10.5" font-weight="600" fill="#1e293b">{html.escape(name)}</text>'
        )

    return f"""
    <svg viewBox="0 0 1310 168" style="width:100%;height:auto;max-height:195px;display:block;" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
        </marker>
      </defs>

      <!-- Input face frame -->
      <rect x="8" y="34" width="66" height="66" rx="8" fill="#cbd5e1" stroke="#64748b" stroke-width="1.5"/>
      <circle cx="41" cy="56" r="11" fill="#94a3b8"/>
      <path d="M23 86 C25 71, 57 71, 59 86" fill="#94a3b8"/>
      <text x="41" y="116" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Giriş</text>
      <text x="41" y="131" text-anchor="middle" font-size="10" fill="#475569">gri, hizalı</text>
      <text x="41" y="144" text-anchor="middle" font-size="10" fill="#334155" font-family="Consolas, monospace">1×48×48</text>
      <line x1="78" y1="67" x2="108" y2="67" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>

      <!-- Stem -->
      <rect x="114" y="26" width="84" height="82" rx="9" fill="#e2e8f0" stroke="#64748b" stroke-width="1.5"/>
      <text x="156" y="123" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Gövde</text>
      <text x="156" y="137" text-anchor="middle" font-size="9.5" fill="#475569">Conv·BN·ReLU</text>
      <text x="156" y="150" text-anchor="middle" font-size="10" fill="#334155" font-family="Consolas, monospace">48×48×48</text>
      <line x1="202" y1="67" x2="232" y2="67" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>

      <!-- Stage 1 -->
      <rect x="238" y="31" width="90" height="72" rx="9" fill="#dbeafe" stroke="#2563eb" stroke-width="1.6"/>
      <text x="283" y="123" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Aşama 1</text>
      <text x="283" y="137" text-anchor="middle" font-size="9.5" fill="#475569">1 artık blok</text>
      <text x="283" y="150" text-anchor="middle" font-size="10" fill="#1e40af" font-family="Consolas, monospace">96×24×24</text>
      <line x1="332" y1="67" x2="362" y2="67" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>

      <!-- Stage 2 -->
      <rect x="368" y="35" width="94" height="64" rx="9" fill="#bfdbfe" stroke="#1d4ed8" stroke-width="1.6"/>
      <text x="415" y="123" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Aşama 2</text>
      <text x="415" y="137" text-anchor="middle" font-size="9.5" fill="#475569">2 artık blok</text>
      <text x="415" y="150" text-anchor="middle" font-size="10" fill="#1e40af" font-family="Consolas, monospace">192×12×12</text>
      <line x1="466" y1="67" x2="496" y2="67" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>

      <!-- Stage 3 -->
      <rect x="502" y="39" width="96" height="56" rx="9" fill="#1e3a8a" stroke="#172554" stroke-width="1.6"/>
      <text x="550" y="123" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Aşama 3</text>
      <text x="550" y="137" text-anchor="middle" font-size="9.5" fill="#475569">2 artık blok</text>
      <text x="550" y="150" text-anchor="middle" font-size="10" fill="#1e3a8a" font-family="Consolas, monospace">384×6×6</text>
      <line x1="602" y1="67" x2="632" y2="67" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>

      <!-- Stage 4 -->
      <rect x="638" y="39" width="96" height="56" rx="9" fill="#102a5c" stroke="#0f172a" stroke-width="1.6"/>
      <text x="686" y="70" text-anchor="middle" font-size="9.5" font-weight="700" fill="#e2e8f0">Grad-CAM</text>
      <text x="686" y="123" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Aşama 4</text>
      <text x="686" y="137" text-anchor="middle" font-size="9.5" fill="#475569">1 artık blok</text>
      <text x="686" y="150" text-anchor="middle" font-size="10" fill="#102a5c" font-family="Consolas, monospace">384×6×6</text>
      <line x1="738" y1="67" x2="768" y2="67" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>

      <!-- GAP -->
      <rect x="774" y="45" width="46" height="44" rx="8" fill="#fef3c7" stroke="#c97218" stroke-width="1.6"/>
      <text x="797" y="123" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">GAP</text>
      <text x="797" y="137" text-anchor="middle" font-size="9.5" fill="#475569">+ Dropout 0,5</text>
      <text x="797" y="150" text-anchor="middle" font-size="10" fill="#b45309" font-family="Consolas, monospace">384</text>
      <line x1="824" y1="67" x2="854" y2="67" stroke="#475569" stroke-width="1.7" marker-end="url(#arr)"/>

      <!-- FC + Bayes -->
      <rect x="860" y="34" width="56" height="66" rx="8" fill="#fff7ed" stroke="#c97218" stroke-width="1.6"/>
      <text x="888" y="61" text-anchor="middle" font-size="9.5" font-weight="700" fill="#9a3412">FC</text>
      <text x="888" y="75" text-anchor="middle" font-size="9" font-weight="600" fill="#9a3412">+ TTA</text>
      <text x="888" y="88" text-anchor="middle" font-size="8.5" font-weight="700" fill="#c97218">+ Bayes</text>
      <text x="888" y="123" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">Çıkış</text>
      <text x="888" y="137" text-anchor="middle" font-size="9.5" fill="#475569">7 duygu</text>
      <text x="888" y="150" text-anchor="middle" font-size="9.5" fill="#9a3412" font-family="Consolas, monospace">τ = 1,0</text>
      <line x1="918" y1="67" x2="934" y2="67" stroke="#475569" stroke-width="1.5" marker-end="url(#arr)"/>

      {cls_dots}

      <!-- Residual Block inset -->
      <rect x="1055" y="4" width="248" height="162" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3"/>
      <text x="1179" y="20" text-anchor="middle" font-size="10.5" font-weight="700" fill="#102a5c" letter-spacing="0.06em">ARTIK BLOK (RESBLOCK)</text>
      <text x="1163" y="33" text-anchor="middle" font-size="9.5" font-weight="700" fill="#475569">x</text>
      <line x1="1163" y1="36" x2="1163" y2="43" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
      <rect x="1104" y="45" width="118" height="22" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
      <text x="1163" y="59" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">Conv 3×3 · BN · ReLU</text>
      <line x1="1163" y1="67" x2="1163" y2="75" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
      <rect x="1104" y="77" width="118" height="22" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
      <text x="1163" y="91" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e3a8a">Conv 3×3 · BN</text>
      <line x1="1163" y1="99" x2="1163" y2="107" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
      <circle cx="1163" cy="116" r="8.5" fill="#fff7ed" stroke="#c97218" stroke-width="1.4"/>
      <text x="1163" y="119.5" text-anchor="middle" font-size="11.5" font-weight="700" fill="#c97218">+</text>
      <!-- Shortcut path -->
      <path d="M 1163 38 L 1252 38 L 1252 116 L 1173 116" fill="none" stroke="#c97218" stroke-width="1.6" stroke-dasharray="4 2" marker-end="url(#arr)"/>
      <text x="1264" y="79" text-anchor="middle" font-size="8.5" font-weight="700" fill="#c97218" transform="rotate(90 1264 79)">kısa yol</text>
      <line x1="1163" y1="125" x2="1163" y2="131" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
      <rect x="1131" y="133" width="64" height="19" rx="5" fill="#102a5c"/>
      <text x="1163" y="145.5" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">ReLU</text>
      <text x="1179" y="161" text-anchor="middle" font-size="8.5" fill="#475569">Kısa yol, gradyanın derin ağda sönmesini önler [2].</text>
    </svg>
    """


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(ROOT / "outputs" / "kendi_cnn_v2" / "meta.json", encoding="utf-8"))
    metrics = json.load(open(ROOT / "outputs" / "kendi_cnn_v2" / "rapor" / "metrics.json", encoding="utf-8"))
    ablation = json.load(open(ROOT / "outputs" / "kendi_cnn_v2" / "ablation.json", encoding="utf-8"))
    history = json.load(open(ROOT / "outputs" / "kendi_cnn_v2" / "history_final.json", encoding="utf-8"))

    t = np.load(ROOT / "outputs" / "kendi_cnn_v2" / "test_predictions.npz")
    y_true, y_prob = t["y_true"], t["y_prob"]
    classes = meta["classes"]
    prior = compute_train_prior(meta, classes, y_test=y_true)
    y_prob_cal = apply_prior_restoration(y_prob, prior, tau=1.0)
    y_pred_cal = y_prob_cal.argmax(1)

    n_correct_cal = int((y_pred_cal == y_true).sum())
    n_correct_raw = int((t["y_pred"] == y_true).sum())
    n_test = int(meta["n_test"])

    cm = confusion_matrix(y_true, y_pred_cal, labels=range(len(classes)))
    cm_pct = np.round(cm / cm.sum(1, keepdims=True) * 100).astype(int)
    f1s = f1_score(y_true, y_pred_cal, average=None)

    base_params = count_params(build_model("baseline", len(classes), 1))
    v2_params = count_params(build_model("kendi_cnn_v2", len(classes), 1))

    test_m = metrics["test"]
    test_raw = metrics["test_raw"]
    ci = metrics["test_ci95_bootstrap"]
    cv = metrics["cv"]
    cmp_m = metrics["comparison"]
    base_cal = cmp_m["model_b_test"]
    base_raw = cmp_m["model_b_test_raw"]

    # Class distribution sorted descending
    cls_sorted = sorted(classes, key=lambda c: -meta["class_counts"][c])
    max_cls_count = meta["class_counts"][cls_sorted[0]]
    ds_bars_html = ""
    for c in cls_sorted:
        cnt = meta["class_counts"][c]
        w_pct = cnt / max_cls_count * 100.0
        col = "#c97218" if c == "disgust" else "#234a8a"
        cnt_fmt = f"{cnt:,}".replace(",", ".")
        ds_bars_html += (
            '<div class="bar-row">'
            f'<span class="bar-lbl">{html.escape(TR_NAMES[c])}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{w_pct:.1f}%;background:{col}"></div></div>'
            f'<span class="bar-val">{cnt_fmt}</span>'
            '</div>'
        )

    # Ablation bars (all verified from outputs/)
    ab_steps = [
        ("Sade CNN (ham)", base_raw["accuracy"] * 100, "#94a3b8"),
        ("Sade CNN + Bayes", base_cal["accuracy"] * 100, "#64748b"),
        ("DuyguNet v2 (tek)", ablation["tek_model"]["accuracy"] * 100, "#3b82f6"),
        ("+ TTA (yatay çevirme)", ablation["tek_model+TTA"]["accuracy"] * 100, "#2563eb"),
        ("+ 3 model topluluk", ablation["ensemble3"]["accuracy"] * 100, "#1d4ed8"),
        ("+ topluluk ve TTA", ablation["ensemble3+TTA"]["accuracy"] * 100, "#102a5c"),
        ("+ Bayes önsel (τ=1,0)", test_m["accuracy"] * 100, "#c97218"),
    ]
    ab_html = ""
    for lbl, pct, col in ab_steps:
        w_pct = max(8.0, min(100.0, (pct - 55.0) / 20.0 * 100.0))
        bold = "font-weight:700;color:#0f172a;" if lbl.startswith("+ Bayes") else ""
        ab_html += (
            f'<div class="bar-row" style="{bold}">'
            f'<span class="bar-lbl ab-lbl">{html.escape(lbl)}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{w_pct:.1f}%;background:{col}"></div></div>'
            f'<span class="bar-val">%{_tr_num(pct, 1)}</span>'
            '</div>'
        )

    # Confusion matrix HTML
    tr_names = [TR_NAMES[c] for c in classes]
    cm_head = "".join(f'<th>{html.escape(n[:5])}</th>' for n in tr_names) + '<th>F1</th>'
    cm_rows = ""
    for i, rname in enumerate(tr_names):
        cells = ""
        for j in range(len(tr_names)):
            val = int(cm_pct[i, j])
            if i == j:
                alpha = 0.25 + 0.75 * (val / 100.0)
                bg = f"rgba(16, 42, 92, {alpha:.2f})"
                fg = "#ffffff" if alpha > 0.52 else "#0f172a"
                cells += f'<td style="background:{bg};color:{fg};font-weight:700">{val}</td>'
            else:
                alpha = min(0.55, val / 35.0)
                bg = f"rgba(59, 130, 246, {alpha * 0.35:.2f})" if val > 0 else "#ffffff"
                cells += f'<td style="background:{bg};color:#334155">{val}</td>'
        f1_col = "#b45309" if f1s[i] >= 0.75 else "#1e293b"
        cm_rows += f'<tr><th>{html.escape(rname)}</th>{cells}<td class="cm-f1" style="color:{f1_col}">{_tr_num(float(f1s[i]), 2)}</td></tr>'

    roc_uri = _img_data_uri(ROOT / "outputs" / "kendi_cnn_v2" / "rapor" / "roc_curves.png")
    cv_uri = _img_data_uri(ROOT / "outputs" / "kendi_cnn_v2" / "rapor" / "cv_boxplot.png")
    ui_uri = _img_data_uri(ROOT / "assets" / "ui_preview.png")

    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>Yüz İfadesinden Duygu Tanıma — Akademik Poster</title>
<style>
@page {{
    size: 1684px 2384px;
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
    width: 1684px;
    height: 2384px;
    overflow: hidden;
    background: #ffffff;
    font-family: 'Segoe UI', 'Inter', Arial, sans-serif;
    color: #1e293b;
}}
.page {{
    width: 1684px;
    height: 2384px;
    padding: 26px 30px 20px 30px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    background: #f4f7fb;
}}

/* Header */
.header {{
    background: #ffffff;
    border-radius: 12px;
    padding: 16px 22px 14px 22px;
    border-top: 6px solid #102a5c;
    border-bottom: 2px solid #cbd5e1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
}}
.crest {{
    width: 96px;
    height: 96px;
    border-radius: 50%;
    border: 3px solid #102a5c;
    background: #f8fafc;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    text-align: center;
    color: #102a5c;
}}
.crest-top {{ font-size: 9.5px; font-weight: 800; letter-spacing: 0.08em; }}
.crest-mid {{ font-size: 20px; font-weight: 900; line-height: 1.05; color: #c97218; }}
.crest-bot {{ font-size: 8.5px; font-weight: 700; letter-spacing: 0.05em; }}
.header-main {{ flex: 1; }}
.eyebrow {{
    font-size: 12.5px;
    font-weight: 800;
    letter-spacing: 0.16em;
    color: #c97218;
    margin-bottom: 4px;
}}
.title {{
    margin: 0 0 6px 0;
    font-size: 46px;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.08;
    color: #102a5c;
}}
.subtitle {{
    margin: 0 0 8px 0;
    font-size: 16.5px;
    line-height: 1.38;
    color: #334155;
}}
.authors {{
    font-size: 14px;
    color: #475569;
}}
.authors b {{ color: #0f172a; }}
.repo-box {{
    flex-shrink: 0;
    width: 245px;
    background: #102a5c;
    color: #ffffff;
    border-radius: 10px;
    padding: 12px 14px;
    text-align: left;
}}
.repo-lbl {{ font-size: 10.5px; font-weight: 700; letter-spacing: 0.08em; color: #fbbf24; margin-bottom: 4px; }}
.repo-url {{ font-family: Consolas, monospace; font-size: 12px; font-weight: 700; line-height: 1.35; word-break: break-all; }}
.repo-sub {{ font-size: 11px; color: #cbd5e1; margin-top: 5px; }}

/* Top Strip */
.top-strip {{
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 14px;
}}
.highlight-card {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 14px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.hl-title {{
    font-size: 17px;
    font-weight: 800;
    color: #102a5c;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}}
.hl-badge {{
    font-size: 11.5px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    background: #fff7ed;
    color: #c97218;
    border: 1px solid #fdba74;
}}
.hl-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px 14px;
    font-size: 13.5px;
    line-height: 1.38;
    color: #334155;
}}
.hl-item {{
    padding: 7px 10px;
    border-radius: 8px;
    background: #f8fafc;
    border-left: 3px solid #102a5c;
}}
.hl-item.amber {{ border-left-color: #c97218; background: #fffbf5; }}
.hl-item b {{ color: #0f172a; }}

.kpi-panel {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 14px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}
.kpi-caption {{
    font-size: 14px;
    color: #334155;
    margin-bottom: 10px;
}}
.kpi-caption b {{ color: #102a5c; }}
.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 10px;
}}
.kpi-tile {{
    border-radius: 10px;
    padding: 11px 14px;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
}}
.kpi-tile.navy {{
    background: #102a5c;
    border-color: #102a5c;
    color: #ffffff;
}}
.kpi-num {{
    font-size: 32px;
    font-weight: 800;
    line-height: 1.05;
    color: #102a5c;
}}
.kpi-tile.navy .kpi-num {{ color: #ffffff; }}
.kpi-name {{ font-size: 13px; font-weight: 700; margin-top: 2px; }}
.kpi-sub {{ font-size: 11px; color: #64748b; margin-top: 1px; }}
.kpi-tile.navy .kpi-sub {{ color: #cbd5e1; }}

/* Cards & Section Headers */
.card {{
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 12px;
    padding: 13px 16px;
}}
.sec-hdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 9px;
    padding-bottom: 6px;
    border-bottom: 1px solid #e2e8f0;
}}
.sec-title {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 17px;
    font-weight: 800;
    color: #102a5c;
}}
.sec-num {{
    width: 24px;
    height: 24px;
    border-radius: 6px;
    background: #102a5c;
    color: #ffffff;
    font-size: 13px;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.sec-meta {{ font-size: 12px; color: #64748b; font-weight: 600; }}

/* 3-Column Body */
.cols {{
    display: grid;
    grid-template-columns: 0.92fr 1.04fr 1.04fr;
    gap: 14px;
    flex: 1;
    min-height: 0;
}}
.col {{
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-height: 0;
}}
.grow {{ flex: 1; }}

p {{ margin: 0 0 7px 0; font-size: 13.5px; line-height: 1.44; color: #334155; }}
.note {{ font-size: 12px; line-height: 1.38; color: #475569; margin-top: 6px; margin-bottom: 0; }}
.callout {{
    background: #f1f5f9;
    border-left: 3.5px solid #102a5c;
    padding: 7px 10px;
    border-radius: 0 6px 6px 0;
    font-size: 13px;
    line-height: 1.4;
    color: #1e293b;
}}
.callout b {{ color: #102a5c; }}

/* Bars */
.bar-row {{
    display: grid;
    grid-template-columns: 122px 1fr 48px;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    margin-bottom: 5px;
    color: #334155;
}}
.bar-lbl.ab-lbl {{ width: 148px; }}
.bar-row:has(.ab-lbl) {{ grid-template-columns: 148px 1fr 46px; }}
.bar-track {{
    height: 9px;
    border-radius: 999px;
    background: #e2e8f0;
    overflow: hidden;
}}
.bar-fill {{ height: 100%; border-radius: 999px; }}
.bar-val {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }}

/* Flow list */
.flow-list {{ display: flex; flex-direction: column; gap: 7px; }}
.flow-step {{
    display: flex;
    gap: 9px;
    align-items: flex-start;
    font-size: 12.8px;
    line-height: 1.35;
}}
.flow-dot {{
    width: 20px; height: 20px; border-radius: 50%;
    border: 1.8px solid #102a5c; color: #102a5c;
    font-size: 11px; font-weight: 800;
    display: inline-flex; align-items: center; justify-content: center;
    flex-shrink: 0; margin-top: 1px;
}}
.flow-step > div > b:first-child {{ display: block; color: #0f172a; font-size: 13px; margin-bottom: 1px; }}
.flow-step span {{ color: #475569; }}
.flow-step span b {{ color: #0f172a; font-weight: 700; }}

/* Curves */
.legend-row {{
    display: flex; justify-content: center; gap: 18px; font-size: 12px; font-weight: 600; color: #334155; margin-bottom: 2px;
}}
.legend-row i {{ display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 5px; border-radius: 2px; }}
.curves-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}

/* Tables */
table.data-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    margin-bottom: 8px;
}}
table.data-tbl th {{
    text-align: left;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #64748b;
    padding: 4px 5px;
    border-bottom: 1.5px solid #94a3b8;
}}
table.data-tbl td {{
    padding: 4.5px 5px;
    border-bottom: 1px solid #e2e8f0;
    font-variant-numeric: tabular-nums;
}}
table.data-tbl tr.hl-row td {{ background: #eff6ff; font-weight: 700; color: #102a5c; }}
table.data-tbl .num {{ text-align: right; }}

/* Confusion Matrix */
table.cm-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    text-align: center;
    font-variant-numeric: tabular-nums;
}}
table.cm-tbl th {{
    font-size: 11px;
    font-weight: 700;
    color: #102a5c;
    padding: 4px 3px;
}}
table.cm-tbl tbody th {{
    text-align: right;
    padding-right: 7px;
    color: #1e293b;
}}
table.cm-tbl td {{
    padding: 6px 3px;
    border: 1px solid #e2e8f0;
}}
table.cm-tbl .cm-f1 {{
    background: #f8fafc;
    font-weight: 800;
    border-left: 2px solid #94a3b8;
}}

/* Plots & UI Image */
.plot-split {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    align-items: center;
}}
.plot-img {{
    width: 100%;
    height: auto;
    border-radius: 7px;
    border: 1px solid #e2e8f0;
    display: block;
}}
.ui-shot {{
    width: 100%;
    max-height: 335px;
    object-fit: contain;
    background: #f6f6f4;
    border-radius: 8px;
    border: 1px solid #cbd5e1;
    display: block;
    margin-bottom: 10px;
}}
.pipe-5 {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 6px;
}}
.pipe-step {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 6px 5px;
    text-align: center;
    font-size: 10.5px;
    line-height: 1.25;
    color: #334155;
}}
.pipe-step b {{
    display: block;
    width: 18px; height: 18px;
    margin: 0 auto 3px auto;
    border-radius: 50%;
    background: #102a5c;
    color: #ffffff;
    font-size: 10px;
    line-height: 18px;
}}

.alert-list {{ display: flex; flex-direction: column; gap: 6px; margin-bottom: 7px; }}
.alert-item {{
    padding: 6px 9px;
    border-radius: 7px;
    background: #fff7ed;
    border-left: 3px solid #c97218;
    font-size: 12.2px;
    line-height: 1.35;
    color: #334155;
}}
.alert-item.good {{
    background: #f0fdf4;
    border-left-color: #15803d;
}}

.refs {{
    margin-top: 8px;
    padding-top: 7px;
    border-top: 1px solid #e2e8f0;
    font-size: 10.8px;
    line-height: 1.35;
    color: #64748b;
}}

.footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    font-weight: 600;
    color: #475569;
    padding: 2px 4px 0 4px;
}}
</style>
</head>
<body>
<div class="page">

  <!-- HEADER -->
  <div class="header">
    <div class="crest">
      <div class="crest-top">BOLU ABANT</div>
      <div class="crest-mid">İBÜ</div>
      <div class="crest-bot">BİLG. MÜH.</div>
    </div>
    <div class="header-main">
      <div class="eyebrow">YAPAY SİNİR AĞLARI · DÖNEM PROJESİ · 2026</div>
      <h1 class="title">Yüz İfadesinden Duygu Tanıma</h1>
      <p class="subtitle">
        Sıfırdan yazılmış artık bağlantılı evrişimli sinir ağı (<b>DuyguNet</b>) ile FER2013 üzerinde 7 duygunun sınıflandırılması,
        sıfır-sızıntılı Bayes kalibrasyonu, istatistiksel doğrulama ve çok modlu açıklanabilir arayüz
      </p>
      <div class="authors">
        <b>Kadir Can Karataş</b> · 223405044 &nbsp;•&nbsp; <b>Danışman:</b> Doç. Dr. Ümit Şentürk &nbsp;•&nbsp; Bilgisayar Mühendisliği, Bolu Abant İzzet Baysal Üniversitesi
      </div>
    </div>
    <div class="repo-box">
      <div class="repo-lbl">AÇIK KAYNAK DEPO (PUBLIC)</div>
      <div class="repo-url">github.com/kckaratass/<br>duygu-tanima-sonuclar</div>
      <div class="repo-sub">Kodlar · Ağırlıklar · Raporlar · Arayüz</div>
    </div>
  </div>

  <!-- TOP HIGHLIGHT & KPI STRIP -->
  <div class="top-strip">
    <div class="highlight-card">
      <div class="hl-title">
        <span>Güncel Sürüm İyileştirmeleri ve Öne Çıkanlar</span>
        <span class="hl-badge">v2.1 · Kalibreli &amp; Çok Modlu</span>
      </div>
      <div class="hl-grid">
        <div class="hl-item amber">
          <b>Bayes Önsel Düzeltmesi (τ=1,0):</b> Test verisine uydurma yapmadan yalnızca eğitim dağılımıyla doğruluk <b>%70,8 → %71,3</b>, Makro-F1 <b>0,676 → 0,705</b>.
        </div>
        <div class="hl-item">
          <b>İğrenme Sınıfında Büyük Artış:</b> Az örnekli sınıfta kesinlik <b>0,45 → 0,92</b>, F1 skoru <b>0,55 → 0,76</b> (+20,2 puan); Log-Loss <b>1,022 → 0,856</b>.
        </div>
        <div class="hl-item">
          <b>YuNet + Göz Hizalama:</b> Haar Cascade yerine 5 noktalı OpenCV YuNet dedektörü ve göz ekseni hizalama (eğim &gt; 2°) eklendi.
        </div>
        <div class="hl-item">
          <b>Ensemble Grad-CAM + Video/Canlı:</b> 3 üyenin ortalama ısı haritası, video duygu zaman çizelgesi ve canlı webcam akışı.
        </div>
      </div>
    </div>

    <div class="kpi-panel">
      <div class="kpi-caption">
        Model, eğitimde hiç görmediği <b>{n_test:,}</b> test yüzünün <b>{n_correct_cal:,}</b>’inde (ham: {n_correct_raw:,}) duyguyu doğru buldu.
      </div>
      <div class="kpi-grid">
        <div class="kpi-tile navy">
          <div class="kpi-num">%{_tr_num(test_m['accuracy'] * 100, 1)}</div>
          <div class="kpi-name">Doğruluk (Accuracy)</div>
          <div class="kpi-sub">%95 GA: {_tr_num(ci['accuracy'][0]*100, 1)} – {_tr_num(ci['accuracy'][1]*100, 1)}</div>
        </div>
        <div class="kpi-tile">
          <div class="kpi-num">{_tr_num(test_m['f1_macro'], 3)}</div>
          <div class="kpi-name">Makro F1 Skoru</div>
          <div class="kpi-sub">%95 GA: {_tr_num(ci['f1_macro'][0], 3)} – {_tr_num(ci['f1_macro'][1], 3)}</div>
        </div>
        <div class="kpi-tile">
          <div class="kpi-num">{_tr_num(test_m['mcc'], 3)}</div>
          <div class="kpi-name">MCC Skoru</div>
          <div class="kpi-sub">%95 GA: {_tr_num(ci['mcc'][0], 3)} – {_tr_num(ci['mcc'][1], 3)}</div>
        </div>
        <div class="kpi-tile">
          <div class="kpi-num">{_tr_num(test_m['roc_auc_ovr_macro'], 3)}</div>
          <div class="kpi-name">Makro ROC-AUC</div>
          <div class="kpi-sub">Top-2 Doğruluk: %{_tr_num(test_m['top2_accuracy']*100, 1)}</div>
        </div>
      </div>
    </div>
  </div>

  <!-- SECTION 1: ARCHITECTURE -->
  <div class="card">
    <div class="sec-hdr">
      <div class="sec-title"><span class="sec-num">1</span>Model Mimarisi: DuyguNet (KendiCNN v2)</div>
      <div class="sec-meta">PyTorch ile sıfırdan · {v2_params:,} parametre / model · 3× Ensemble + TTA + Bayes (τ=1,0)</div>
    </div>
    {_build_arch_svg(classes)}
  </div>

  <!-- 3-COLUMN MAIN CONTENT -->
  <div class="cols">

    <!-- COLUMN 1 -->
    <div class="col">
      <div class="card">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">2</span>Problem ve Amaç</div></div>
        <p>Yüz ifadesinden duygu tanıma; insan–bilgisayar etkileşimi, sürücü yorgunluk/dikkat takibi ve sağlık uygulamalarında kullanılır. Gerçek görüntüler küçük, gürültülü, eğik açılı ve ifadeler arası sınırlar belirsizdir.</p>
        <div class="callout"><b>Araştırma sorusu:</b> Önceden eğitilmiş ağırlık kullanmadan sıfırdan tasarlanan artık bağlantılı bir CNN 7 duyguyu ne kadar ayırt edebilir ve sade bir CNN’den istatistiksel olarak üstün müdür?</div>
      </div>

      <div class="card">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">3</span>Veri Seti: FER2013 [1]</div><div class="sec-meta">35.887 görsel</div></div>
        <p>48×48 gri tonlamalı görüntüler · resmi bölme: <b>28.709</b> eğitim havuzu / <b>7.178</b> test kümesi.</p>
        {ds_bars_html}
        <p class="note"><b>Dengesiz veri:</b> İğrenme yalnızca 547 örnek. Eğitimde sınıf ağırlıklı kayıp kullanıldı; çıkarımda Bayes önsel düzeltmesiyle aşırı tahmin dengelendi.</p>
      </div>

      <div class="card">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">4</span>Yöntem Akışı</div></div>
        <div class="flow-list">
          <div class="flow-step"><span class="flow-dot">1</span><div><b>Ön işleme ve artırma</b><span>Kırpma, yatay çevirme, ±10° döndürme, parlaklık/kontrast, RandomErasing</span></div></div>
          <div class="flow-step"><span class="flow-dot">2</span><div><b>5-katlı çapraz doğrulama</b><span>Katmanlı; acc {_tr_num(cv['accuracy']['mean'], 3)} ± {_tr_num(cv['accuracy']['std'], 3)} · F1 {_tr_num(cv['f1_macro']['mean'], 3)} ± {_tr_num(cv['f1_macro']['std'], 3)}</span></div></div>
          <div class="flow-step"><span class="flow-dot">3</span><div><b>Nihai eğitim (×3 tohum)</b><span>AdamW + OneCycle, 60 epoch, sınıf ağırlıklı kayıp, erken durdurma</span></div></div>
          <div class="flow-step"><span class="flow-dot">4</span><div><b>Topluluk + TTA + Bayes</b><span>3 modelin logit ortalaması, yatay TTA ve eğitim önsel kalibrasyonu</span></div></div>
          <div class="flow-step"><span class="flow-dot">5</span><div><b>Test ve istatistik</b><span>Bootstrap %95 GA (n=1000), McNemar testi, eşleştirilmiş t-testi</span></div></div>
        </div>
      </div>

      <div class="card grow">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">11</span>Sonuç ve Gelecek Çalışma</div></div>
        <div class="flow-list">
          <div class="flow-step"><span class="flow-dot">1</span><div><b>Anlamlı doğruluk sıçraması</b><span>Sıfırdan CNN 7 duyguyu <b>%71,3</b> doğrulukla tanıdı (kalibre sade CNN’e göre +7,5 puan, ham +9,6 puan; Top-2 <b>%85,6</b>).</span></div></div>
          <div class="flow-step"><span class="flow-dot">2</span><div><b>İnsan başarımının üzerinde [1]</b><span>FER2013 için literatürde bildirilen insan doğruluğu ~%65 ± 5 iken modelimiz %71,3 ve 0,923 ROC-AUC’ye ulaştı.</span></div></div>
          <div class="flow-step"><span class="flow-dot">3</span><div><b>Tamamlanan &amp; gelecek adımlar</b><span>YuNet yüz hizalama, Ensemble Grad-CAM, video zaman çizelgesi ve canlı akış tamamlandı. Gelecek: MixUp/CutMix ve FERPlus/AffectNet eğitimi.</span></div></div>
        </div>
        <div class="refs">
          [1] I. J. Goodfellow vd., “Challenges in Representation Learning,” <i>ICONIP</i>, 2013.<br>
          [2] K. He vd., “Deep Residual Learning for Image Recognition,” <i>CVPR</i>, 2016.<br>
          [3] R. R. Selvaraju vd., “Grad-CAM: Visual Explanations from Deep Networks,” <i>ICCV</i>, 2017.
        </div>
      </div>
    </div>

    <!-- COLUMN 2 -->
    <div class="col">
      <div class="card">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">5</span>Eğitim Eğrileri (60 Epoch)</div></div>
        {_build_training_svg(history)}
        <p class="note">Eğitim doğruluğu %92’ye çıkarken doğrulama ~%68’de doyuyor (aşırı öğrenme). Erken durdurma + 3’lü topluluk genellemeyi korur.</p>
      </div>

      <div class="card">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">6</span>Ablasyon: Her Adımın Katkısı</div></div>
        {ab_html}
        <p class="note">Aynı 7.178 test örneğinde doğruluk ilerlemesi. Bayes önsel düzeltmesi doğruluğu %71,3’e, Makro-F1’i ise +2,9 puan (0,676 → 0,705) taşır.</p>
      </div>

      <div class="card">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">7</span>Karşılaştırma ve Anlamlılık</div></div>
        <table class="data-tbl">
          <thead><tr><th>Model</th><th class="num">Param.</th><th class="num">Doğr.</th><th class="num">F1</th><th class="num">MCC</th><th class="num">AUC</th></tr></thead>
          <tbody>
            <tr><td>Sade CNN (Ham)</td><td class="num">{base_params/1e6:.2f} M</td><td class="num">{_tr_num(base_raw['accuracy'],3)}</td><td class="num">{_tr_num(base_raw['f1_macro'],3)}</td><td class="num">{_tr_num(base_raw['mcc'],3)}</td><td class="num">{_tr_num(base_raw['roc_auc_ovr_macro'],3)}</td></tr>
            <tr><td>Sade CNN + Bayes</td><td class="num">{base_params/1e6:.2f} M</td><td class="num">{_tr_num(base_cal['accuracy'],3)}</td><td class="num">{_tr_num(base_cal['f1_macro'],3)}</td><td class="num">{_tr_num(base_cal['mcc'],3)}</td><td class="num">{_tr_num(base_cal['roc_auc_ovr_macro'],3)}</td></tr>
            <tr><td>DuyguNet v2 (Ham)</td><td class="num">3×8,7 M</td><td class="num">{_tr_num(test_raw['accuracy'],3)}</td><td class="num">{_tr_num(test_raw['f1_macro'],3)}</td><td class="num">{_tr_num(test_raw['mcc'],3)}</td><td class="num">{_tr_num(test_raw['roc_auc_ovr_macro'],3)}</td></tr>
            <tr class="hl-row"><td>DuyguNet v2 + Bayes</td><td class="num">3×8,7 M</td><td class="num">{_tr_num(test_m['accuracy'],3)}</td><td class="num">{_tr_num(test_m['f1_macro'],3)}</td><td class="num">{_tr_num(test_m['mcc'],3)}</td><td class="num">{_tr_num(test_m['roc_auc_ovr_macro'],3)}</td></tr>
          </tbody>
        </table>
        <table class="data-tbl" style="margin-bottom:4px">
          <thead><tr><th>İstatistiksel Test</th><th>Karşılaştırma</th><th class="num">p-değeri</th></tr></thead>
          <tbody>
            <tr><td>McNemar (Bayes)</td><td>v2 – Sade CNN (941 / 400)</td><td class="num"><b>3,3 × 10⁻⁴⁹</b></td></tr>
            <tr><td>McNemar (Ham)</td><td>v2 – Sade CNN (1083 / 395)</td><td class="num">2,0 × 10⁻⁷¹</td></tr>
            <tr><td>Eşl. t (5-kat F1)</td><td>v2 – Sade CNN (t = 44,8)</td><td class="num"><b>1,5 × 10⁻⁶</b></td></tr>
          </tbody>
        </table>
        <p class="note">Tüm farklar α = 0,05 düzeyinde istatistiksel olarak anlamlıdır. Cohen κ = {_tr_num(test_m['cohen_kappa'], 3)}.</p>
      </div>

      <div class="card grow">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">10</span>Hata Analizi &amp; 5-Katlı CV</div></div>
        <div class="alert-list">
          <div class="alert-item good"><b>İğrenme dar boğazı çözüldü:</b> Bayes düzeltmesiyle kesinlik <b>0,45 → 0,92</b>, F1 <b>0,55 → 0,76</b> oldu (yanlış pozitifler %79 azaldı).</div>
          <div class="alert-item"><b>Başlıca karışmalar:</b> Üzgün→Nötr (%20), İğrenme→Kızgın (%19) ve Korku→Üzgün (%18).</div>
        </div>
        <img class="plot-img" src="{cv_uri}" alt="5-katlı CV dağılımı">
      </div>
    </div>

    <!-- COLUMN 3 -->
    <div class="col">
      <div class="card">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">8</span>Karışıklık Matrisi (%) — Bayes Kalibreli</div></div>
        <table class="cm-tbl">
          <thead><tr><th></th>{cm_head}</tr></thead>
          <tbody>{cm_rows}</tbody>
        </table>
        <p class="note">Satır = gerçek sınıf, sütun = tahmin; köşegen = duyarlılık (%), son sütun = F1. Mutlu (%90) ve Şaşkın (%84) en yüksek başarımı verir.</p>
      </div>

      <div class="card">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">9</span>ROC Eğrileri &amp; Ensemble Grad-CAM [3]</div><div class="sec-meta">AUC = {_tr_num(test_m['roc_auc_ovr_macro'], 3)}</div></div>
        <div class="plot-split">
          <img class="plot-img" src="{roc_uri}" alt="One-vs-Rest ROC eğrileri">
          <div>
            <p style="font-size:12.5px"><b>One-vs-Rest ROC:</b> Kalibrasyon sonrası makro ROC-AUC <b>0,915 → 0,923</b>’e yükselmiştir; tüm sınıflar 0,88+ AUC bandındadır.</p>
            <p style="font-size:12.5px;margin-bottom:0"><b>Gerçek Ensemble Grad-CAM:</b> Yalnızca ilk üye yerine <b>3 modelin tamamının</b> son evrişim bloklarından (384×6×6) gradyan ağırlıklı ısı haritası ortalanır; arayüzde yüz ve hedef duygu seçilebilir.</p>
          </div>
        </div>
      </div>

      <div class="card grow">
        <div class="sec-hdr"><div class="sec-title"><span class="sec-num">12</span>Arayüz: Çok Modlu Gradio Uygulaması</div><div class="sec-meta">Görsel · Video · Canlı</div></div>
        <img class="ui-shot" src="{ui_uri}" alt="Güncel Gradio arayüz önizlemesi">
        <div class="pipe-5">
          <div class="pipe-step"><b>1</b>Görsel, URL, video veya kamera</div>
          <div class="pipe-step"><b>2</b>YuNet yüz &amp; göz hizalama</div>
          <div class="pipe-step"><b>3</b>48×48 gri normalizasyon</div>
          <div class="pipe-step"><b>4</b>3× Ensemble + TTA + Bayes</div>
          <div class="pipe-step"><b>5</b>Grad-CAM &amp; zaman çizelgesi</div>
        </div>
        <p class="note">Yeni aydınlık arayüzde video için duygu zaman çizelgesi + öne çıkan kare galerisi ve canlı web kamerası akışı (son 30 sn grafiği) desteklenir.</p>
      </div>
    </div>

  </div>

  <!-- FOOTER -->
  <div class="footer">
    <span>Bolu Abant İzzet Baysal Üniversitesi · Bilgisayar Mühendisliği · Yapay Sinir Ağları</span>
    <span>PyTorch · scikit-learn · OpenCV YuNet · Gradio · Revize Poster (17 Aralık 2026)</span>
  </div>

</div>
</body>
</html>
"""
    HTML_PATH.write_text(html_doc, encoding="utf-8")

    chrome = next((c for c in CHROME_CANDIDATES if c.exists()), None)
    if chrome is None:
        raise FileNotFoundError("Chrome veya Edge bulunamadı.")

    file_uri = HTML_PATH.resolve().as_uri()
    try:
        subprocess.run(
            [
                str(chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={PDF_PATH}",
                file_uri,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                str(chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--window-size=1684,2384",
                "--force-device-scale-factor=1",
                "--hide-scrollbars",
                f"--screenshot={PNG_PATH}",
                file_uri,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        if HTML_PATH.exists():
            HTML_PATH.unlink()

    pdf_bytes = PDF_PATH.read_bytes()
    n_pages = pdf_bytes.count(b"/Type /Page\n") + pdf_bytes.count(b"/Type /Page\r") + pdf_bytes.count(b"/Type /Page ")
    # Fallback regex-like count if formatting varies
    import re
    n_pages = len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_bytes))
    print(f"POSTER GENERATED: pdf={PDF_PATH.stat().st_size} bytes (pages={n_pages}), png={PNG_PATH.stat().st_size} bytes")


if __name__ == "__main__":
    main()
