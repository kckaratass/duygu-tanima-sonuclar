"""Duygu Tanıma Arayüzü (Gradio)

Görsel yükle / sürükle-bırak / yapıştır, internetten bağlantı (URL) gir, video analiz et veya canlı kamerayı aç.
Akış:
  1) OpenCV YuNet (veya seçilirse Haar Cascade) ile görüntüdeki yüzler ve yüz işaretleri bulunur.
  2) Her yüz göz noktalarına göre hizalanır, kırpılır, gri tonlamaya çevrilir, 48x48'e küçültülür (FER2013 formatı).
  3) Kendi yazdığımız CNN (veya 3'lü ensemble + TTA) her yüz için 7 duygunun olasılığını verir.
  4) Görsel sekmesinde Ensemble Grad-CAM; video sekmesinde zaman çizelgesi; canlı sekmesinde anlık akış sunulur.

Çalıştırma:  python app.py   ->  tarayıcıda http://127.0.0.1:7860
"""
import argparse
import base64
import binascii
import html
import io
import json
from pathlib import Path
import re
import time
import traceback
from urllib.parse import urljoin

import gradio as gr
from PIL import Image, ImageDraw, ImageFont, ImageOps
import requests
import torch
from torchvision import transforms

from src.data import TR_NAMES
from src.explain import GradCAM, overlay_cam
from src.face import DetectedFace, crop_face, detect_faces, eye_tilt_angle
from src.model import Ensemble, build_model
from src.video import analyze_video, plot_emotion_timeline, plot_live_history

ROOT = Path(__file__).parent
COLORS = {
    "angry": (220, 50, 47),
    "disgust": (133, 153, 0),
    "fear": (108, 113, 196),
    "happy": (255, 193, 7),
    "neutral": (147, 161, 161),
    "sad": (38, 139, 210),
    "surprise": (211, 54, 130),
}

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0 Safari/537.36",
    # AVIF bazı Pillow sürümlerinde açılamadığı için istenmiyor
    "Accept": "image/webp,image/png,image/jpeg,image/*;q=0.8,*/*;q=0.5",
    "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
}

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#f8fafc",
    body_background_fill_dark="#090b10",
    block_background_fill="#ffffff",
    block_background_fill_dark="#111520",
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_border_width="0px",
    block_label_shadow="none",
    block_border_width="1px",
    block_border_color="#e2e8f0",
    block_border_color_dark="rgba(255, 255, 255, 0.08)",
)

CUSTOM_CSS = """
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 24px 24px 40px !important;
}
footer { display: none !important; }

/* Ambient Studio Hero */
.hero {
    position: relative;
    overflow: hidden;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 28px;
    flex-wrap: wrap;
    padding: 24px 28px;
    margin-bottom: 18px;
    border-radius: 20px;
    background:
        radial-gradient(620px circle at 8% -25%, rgba(99, 102, 241, 0.14), transparent 60%),
        radial-gradient(520px circle at 96% 125%, rgba(14, 165, 233, 0.11), transparent 55%),
        #ffffff;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.03);
}
.dark .hero, body.dark .hero {
    background:
        radial-gradient(620px circle at 8% -25%, rgba(99, 102, 241, 0.22), transparent 60%),
        radial-gradient(520px circle at 96% 125%, rgba(14, 165, 233, 0.14), transparent 55%),
        #111520;
    border-color: rgba(255, 255, 255, 0.08);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
}
.hero-left { flex: 1 1 460px; min-width: 280px; }
.hero-brand { display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }
.hero-icon {
    width: 40px; height: 40px; border-radius: 11px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%);
    color: #ffffff;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.28);
}
.hero-status {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 5px 12px; border-radius: 999px;
    font-size: 12px; font-weight: 600; letter-spacing: 0.01em;
    background: rgba(99, 102, 241, 0.08);
    color: #4338ca;
    border: 1px solid rgba(99, 102, 241, 0.20);
}
.dark .hero-status, body.dark .hero-status {
    background: rgba(99, 102, 241, 0.14);
    color: #c7d2fe;
    border-color: rgba(165, 180, 252, 0.22);
}
.hero-dot {
    width: 7px; height: 7px; border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.65);
}
.hero-title {
    margin: 0 0 6px 0;
    font-size: 27px; font-weight: 750; letter-spacing: -0.03em; line-height: 1.18;
    color: var(--body-text-color);
}
.hero-sub {
    margin: 0 0 12px 0;
    font-size: 13.5px; line-height: 1.5;
    color: var(--body-text-color-subdued);
}
.hero-legend { display: flex; flex-wrap: wrap; gap: 10px 14px; }
.legend-item {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12px; font-weight: 500;
    color: var(--body-text-color-subdued);
}
.legend-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }

.hero-kpis {
    flex: 0 1 360px;
    display: grid;
    grid-template-columns: repeat(2, minmax(140px, 1fr));
    gap: 10px;
    width: 100%;
}
.kpi-card {
    padding: 12px 15px;
    border-radius: 13px;
    background: rgba(248, 250, 252, 0.85);
    border: 1px solid #e2e8f0;
}
.dark .kpi-card, body.dark .kpi-card {
    background: rgba(9, 11, 16, 0.65);
    border-color: rgba(255, 255, 255, 0.08);
}
.kpi-lbl {
    font-size: 10.5px; font-weight: 600; letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--body-text-color-subdued);
    margin-bottom: 4px;
}
.kpi-val {
    font-size: 21px; font-weight: 700; letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: var(--body-text-color);
    line-height: 1.15;
}
.kpi-val.accent { color: #4f46e5; }
.dark .kpi-val.accent, body.dark .kpi-val.accent { color: #818cf8; }

/* Segmented Pill Tabs */
.tabs > .tab-nav, [role="tablist"] {
    display: inline-flex !important;
    flex-wrap: wrap;
    gap: 4px !important;
    padding: 4px !important;
    border-radius: 12px !important;
    background: var(--background-fill-secondary) !important;
    border: 1px solid var(--border-color-primary) !important;
    border-bottom: 1px solid var(--border-color-primary) !important;
    margin-bottom: 16px !important;
    width: fit-content !important;
}
.tabs > .tab-nav > button, [role="tab"] {
    border: none !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: var(--body-text-color-subdued) !important;
    background: transparent !important;
    transition: all 0.15s ease !important;
    box-shadow: none !important;
}
.tabs > .tab-nav > button::after, [role="tab"]::after { display: none !important; }
.tabs > .tab-nav > button.selected, [role="tab"][aria-selected="true"] {
    background: var(--block-background-fill) !important;
    color: var(--body-text-color) !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12) !important;
}

/* Cards, Labels & Primary CTA */
.block {
    border-radius: 14px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}
.dark .block, body.dark .block {
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22) !important;
}
.block > label > span, .block > .wrap > label > span {
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.015em !important;
    color: var(--body-text-color-subdued) !important;
}
button.primary {
    background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 11px !important;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.25) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
button.primary:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(79, 70, 229, 0.35) !important;
}

/* Verdict & Status Cards */
.verdict-card {
    padding: 16px 18px;
    border-radius: 14px;
    background: #ffffff;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.dark .verdict-card, body.dark .verdict-card {
    background: #111520;
    border-color: rgba(255, 255, 255, 0.08);
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
}
.verdict-empty {
    display: flex; align-items: center; gap: 14px;
}
.verdict-empty-icon {
    width: 38px; height: 38px; border-radius: 10px; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    background: rgba(99, 102, 241, 0.09); color: #4f46e5;
}
.dark .verdict-empty-icon, body.dark .verdict-empty-icon {
    background: rgba(99, 102, 241, 0.16); color: #a5b4fc;
}
.verdict-empty-title {
    font-size: 14px; font-weight: 650; color: var(--body-text-color); margin-bottom: 2px;
}
.verdict-empty-sub {
    font-size: 12.5px; color: var(--body-text-color-subdued); line-height: 1.4;
}
.verdict-error {
    border-color: rgba(244, 63, 94, 0.35);
    background: rgba(244, 63, 94, 0.06);
    color: #be123c;
    font-size: 13.5px; font-weight: 500;
}
.dark .verdict-error, body.dark .verdict-error {
    background: rgba(244, 63, 94, 0.10);
    color: #fda4af;
}
.verdict-top {
    display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 10px;
}
.verdict-emotion {
    display: inline-flex; align-items: center; gap: 10px;
    font-size: 20px; font-weight: 700; letter-spacing: -0.02em; color: var(--body-text-color);
}
.verdict-dot { width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; }
.verdict-conf {
    font-size: 13.5px; font-weight: 700; font-variant-numeric: tabular-nums;
    padding: 4px 10px; border-radius: 999px;
    background: rgba(99, 102, 241, 0.10); color: #4338ca;
}
.dark .verdict-conf, body.dark .verdict-conf {
    background: rgba(99, 102, 241, 0.18); color: #c7d2fe;
}
.conf-track {
    width: 100%; height: 6px; border-radius: 999px; overflow: hidden;
    background: #e2e8f0; margin-bottom: 12px;
}
.dark .conf-track, body.dark .conf-track { background: rgba(255, 255, 255, 0.08); }
.conf-fill { height: 100%; border-radius: 999px; }
.meta-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.meta-chip {
    font-size: 11.5px; font-weight: 500; padding: 3px 9px; border-radius: 7px;
    background: #f1f5f9; color: #475569; border: 1px solid #e2e8f0;
}
.dark .meta-chip, body.dark .meta-chip {
    background: rgba(255, 255, 255, 0.04); color: #94a3b8; border-color: rgba(255, 255, 255, 0.08);
}
.verdict-warn {
    margin-top: 10px; padding: 8px 11px; border-radius: 9px; font-size: 12.5px; line-height: 1.45;
    background: rgba(245, 158, 11, 0.10); border: 1px solid rgba(245, 158, 11, 0.30); color: #b45309;
}
.dark .verdict-warn, body.dark .verdict-warn {
    background: rgba(245, 158, 11, 0.12); color: #fcd34d;
}

.section-bar {
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    padding: 12px 16px 4px 16px;
}
.section-bar-left {
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 14px; font-weight: 650; color: var(--body-text-color);
}
.section-bar-sub { font-size: 12px; color: var(--body-text-color-subdued); }

.app-footer {
    margin-top: 24px;
    padding-top: 14px;
    border-top: 1px solid #e2e8f0;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    font-size: 12px;
    color: var(--body-text-color-subdued);
}
.dark .app-footer, body.dark .app-footer { border-top-color: rgba(255, 255, 255, 0.08); }
"""

_SCAN_ICON = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
    '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
    '<circle cx="9" cy="10" r="1"/><circle cx="15" cy="10" r="1"/>'
    '<path d="M9.5 15a3.5 3.5 0 0 0 5 0"/></svg>'
)
_HEAT_ICON = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>'
)


def _render_verdict_empty(title: str, subtitle: str) -> str:
    return (
        '<div class="verdict-card verdict-empty">'
        f'<div class="verdict-empty-icon">{_SCAN_ICON}</div>'
        f'<div><div class="verdict-empty-title">{html.escape(title)}</div>'
        f'<div class="verdict-empty-sub">{html.escape(subtitle)}</div></div></div>'
    )


def _render_verdict_error(msg: str) -> str:
    return f'<div class="verdict-card verdict-error">{html.escape(msg)}</div>'


def _render_verdict_result(
    emotion_tr: str,
    color_rgb: tuple[int, int, int],
    conf: float,
    threshold: float,
    n_faces: int,
    detector: str,
    align_txt: str,
    cam_txt: str,
    no_face_warning: bool = False,
) -> str:
    rgb = f"rgb({color_rgb[0]}, {color_rgb[1]}, {color_rgb[2]})"
    pct = max(0.0, min(100.0, conf * 100.0))
    warn_html = ""
    if no_face_warning:
        warn_html += (
            '<div class="verdict-warn">Görselde yüz bulunamadı; tüm görüntü tek yüz gibi sınıflandırıldı. '
            'Yüzün önden ve net göründüğü bir görsel deneyin.</div>'
        )
    elif conf < threshold:
        warn_html += (
            '<div class="verdict-warn">Güven değeri seçili eşiğin altında; ifade belirsiz olabilir '
            'veya birden fazla duygu bir arada bulunabilir.</div>'
        )
    chips = [
        f"Tespit edilen yüz: {n_faces}",
        f"Dedektör: {detector}",
        f"Göz hizalama: {align_txt}",
        cam_txt,
    ]
    chips_html = "".join(f'<span class="meta-chip">{html.escape(c)}</span>' for c in chips)
    return (
        '<div class="verdict-card">'
        '<div class="verdict-top">'
        f'<div class="verdict-emotion"><span class="verdict-dot" style="background:{rgb}"></span>'
        f'En Büyük Yüz: {html.escape(emotion_tr)}</div>'
        f'<div class="verdict-conf">%{pct:.1f} güven</div>'
        '</div>'
        f'<div class="conf-track"><div class="conf-fill" style="width:{pct:.1f}%;background:{rgb}"></div></div>'
        f'<div class="meta-chips">{chips_html}</div>'
        f'{warn_html}</div>'
    )


def _render_video_summary(res: dict) -> str:
    if res["detected"] == 0:
        return (
            '<div class="verdict-card">'
            '<div class="verdict-warn" style="margin-top:0">Videoda yüz tespit edilemedi. '
            f'Süre: {res["duration"]:.1f}s · Örneklenen kare: {res["sampled"]} · '
            f'Dedektör: {html.escape(res["used_detector"])}</div></div>'
        )
    pct = res["dominant_ratio"] * 100.0
    chips = [
        f"Süre: {res['duration']:.1f}s",
        f"Örneklenen kare: {res['sampled']}",
        f"Yüz bulunan: {res['detected']}",
        f"Dedektör: {res['used_detector']}",
    ]
    chips_html = "".join(f'<span class="meta-chip">{html.escape(c)}</span>' for c in chips)
    return (
        '<div class="verdict-card">'
        '<div class="verdict-top">'
        f'<div class="verdict-emotion">Baskın Duygu: {html.escape(res["dominant_emotion"])}</div>'
        f'<div class="verdict-conf">%{pct:.1f} kare</div>'
        '</div>'
        f'<div class="conf-track"><div class="conf-fill" style="width:{pct:.1f}%;background:#4f46e5"></div></div>'
        f'<div class="meta-chips">{chips_html}</div></div>'
    )


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sds = ck.get("state_dicts") or [ck["state_dict"]]
    members = []
    for sd in sds:
        m = build_model(ck["arch"], len(ck["classes"]), ck.get("in_ch", 1))
        m.load_state_dict(sd)
        members.append(m)
    model = members[0] if len(members) == 1 else Ensemble(members)
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((ck["img_size"], ck["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ck["mean"], ck["std"]),
    ])
    return model, ck, tf


def _open_image_bytes(data: bytes, ctype: str = "") -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise ValueError(
            f"Bağlantıdaki dosya görsel olarak açılamadı (içerik türü: {ctype or 'bilinmiyor'}). "
            "Görsele sağ tıklayıp 'Resim adresini kopyala' ile doğrudan resim bağlantısını deneyin "
            "ya da görseli indirip yükleyin."
        )
    return ImageOps.exif_transpose(img).convert("RGB")


def fetch_url(url: str) -> Image.Image:
    """İnternetten görsel indirir. Uzantısız bağlantıları, data:image/...;base64 bağlantılarını
    ve resim yerine sayfa veren bağlantıları (og:image) da dener."""
    url = url.strip().strip('"').strip("'")
    if url.startswith("data:image"):
        try:
            return _open_image_bytes(base64.b64decode(url.split(",", 1)[1]), url.split(";")[0][5:])
        except (IndexError, binascii.Error):
            raise ValueError("data:image bağlantısı çözülemedi.")
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("Bağlantı http:// veya https:// ile başlamalı.")
    try:
        r = requests.get(url, headers=BROWSER_HEADERS, timeout=(8, 25), allow_redirects=True)
    except requests.exceptions.Timeout:
        raise ValueError("Site zamanında yanıt vermedi (zaman aşımı). İnternet bağlantınızı kontrol edin.")
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Siteye bağlanılamadı: {type(e).__name__}. İnternet bağlantınızı kontrol edin.")
    if r.status_code != 200:
        raise ValueError(f"Site görseli vermedi (HTTP {r.status_code}). Görseli indirip yüklemeyi deneyin.")
    ctype = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
    if "html" in ctype:
        m = (
            re.search(r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)', r.text, re.I)
            or re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image', r.text, re.I)
        )
        if not m:
            raise ValueError(
                "Bu bağlantı bir web sayfası, resim değil. Görsele sağ tıklayıp "
                "'Resim adresini kopyala' ile doğrudan resim bağlantısını yapıştırın."
            )
        r = requests.get(urljoin(r.url, html.unescape(m.group(1))), headers=BROWSER_HEADERS, timeout=(8, 25))
        if r.status_code != 200:
            raise ValueError(f"Sayfadaki görsel indirilemedi (HTTP {r.status_code}).")
        ctype = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
    return _open_image_bytes(r.content, ctype)


def _draw_face_box(draw: ImageDraw.ImageDraw, idx: int, box, pred_idx: int, prob, classes, tr, font):
    col = COLORS.get(classes[pred_idx], (255, 255, 255))
    bx, by, bw, bh = box
    lw = max(2, bw // 40)
    draw.rectangle([bx, by, bx + bw, by + bh], outline=col, width=lw)
    label = f"{idx + 1}: {tr[pred_idx]} %{prob[pred_idx]*100:.0f}"
    tb = draw.textbbox((bx, by), label, font=font)
    top_y = max(0, by - (tb[3] - tb[1]) - 8)
    draw.rectangle([bx, top_y, bx + (tb[2] - tb[0]) + 8, top_y + (tb[3] - tb[1]) + 8], fill=col)
    draw.text((bx + 4, top_y + 2), label, fill="black", font=font)


def build_ui(ckpt_path):
    model, ck, tf = load_model(ckpt_path)
    cam = GradCAM(model)
    classes = ck["classes"]
    tr = [TR_NAMES.get(c, c) for c in classes]
    mt = None
    mp = Path(ckpt_path).parent / "rapor" / "metrics.json"
    if mp.exists():
        mt = json.load(open(mp, encoding="utf-8"))["test"]
    n_members = len(ck.get("state_dicts") or [0])
    ens_txt = f"{n_members}× Ensemble" if n_members > 1 else "Tek Model"
    tta_txt = " + TTA" if ck.get("tta") else ""
    acc_str = f"%{mt['accuracy'] * 100:.2f}" if mt else "—"
    f1_str = f"{mt['f1_macro']:.3f}" if mt else "—"
    auc_str = f"{mt['roc_auc_ovr_macro']:.3f}" if mt else "—"
    legend_html = "".join(
        f'<span class="legend-item"><span class="legend-dot" '
        f'style="background:rgb({COLORS[c][0]},{COLORS[c][1]},{COLORS[c][2]})"></span>'
        f'{html.escape(TR_NAMES.get(c, c))}</span>'
        for c in classes if c in COLORS
    )
    hero_html = f"""
    <div class="hero">
      <div class="hero-left">
        <div class="hero-brand">
          <div class="hero-icon">{_SCAN_ICON}</div>
          <div class="hero-status"><span class="hero-dot"></span>FER2013 · Sıfırdan Eğitim · OpenCV YuNet</div>
        </div>
        <h1 class="hero-title">Yüz İfadesinden Duygu Tanıma</h1>
        <p class="hero-sub">
          Önceden eğitilmiş ağırlık olmadan sıfırdan eğitilmiş artık bağlantılı CNN
          (<b>{ck['n_params']:,}</b> parametre/model · <b>{ens_txt}{tta_txt}</b>)
        </p>
        <div class="hero-legend">{legend_html}</div>
      </div>
      <div class="hero-kpis">
        <div class="kpi-card">
          <div class="kpi-lbl">Test Doğruluğu</div>
          <div class="kpi-val accent">{acc_str}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">Makro-F1 Skoru</div>
          <div class="kpi-val">{f1_str}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">Makro ROC-AUC</div>
          <div class="kpi-val">{auc_str}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-lbl">Çıkarım Yapısı</div>
          <div class="kpi-val">{n_members}×{tta_txt if tta_txt else ' Model'}</div>
        </div>
      </div>
    </div>
    """
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    def classify(face_gray, use_tta=None):
        tta_on = bool(ck.get("tta")) if use_tta is None else bool(use_tta)
        x = tf(face_gray).unsqueeze(0)
        with torch.no_grad():
            views = [x, torch.flip(x, dims=[3])] if tta_on else [x]
            prob = torch.stack([torch.softmax(model(v), 1) for v in views]).mean(0)[0].numpy()
        return x, prob

    def fail(msg):
        return None, None, None, None, _render_verdict_error(msg), [], [], gr.update(choices=[], value=None)

    def predict(img, url, threshold, detector_choice, align_enabled, cls_choice):
        try:
            return _predict(img, url, threshold, detector_choice, align_enabled, cls_choice)
        except ValueError as e:
            return fail(str(e))
        except Exception as e:
            traceback.print_exc()
            return fail(f"Beklenmeyen hata: {type(e).__name__}: {e}")

    def _predict(img, url, threshold, detector_choice, align_enabled, cls_choice):
        if url and url.strip():
            img = fetch_url(url)
        if img is None:
            raise ValueError("Lütfen bir görsel yükleyin, bir görsel bağlantısı girin veya kameradan çekin.")
        img = img.convert("RGB")
        if min(img.size) < 300:
            k = 300 / min(img.size)
            img = img.resize((round(img.size[0] * k), round(img.size[1] * k)), Image.BICUBIC)
        if max(img.size) > 1600:
            img.thumbnail((1600, 1600))

        det_key = "yunet" if (detector_choice or "").startswith("YuNet") else "haar"
        faces, used_detector = detect_faces(img, detector=det_key)
        note = ""
        if not faces:
            note = (
                "\n\n### ⚠️ Görselde yüz bulunamadı\nTüm görsel tek bir yüz gibi sınıflandırıldı, bu yüzden "
                "sonuç güvenilir değil. Yüzün önden, net ve yeterince büyük göründüğü bir görsel deneyin."
            )
            faces = [DetectedFace(box=(0, 0, img.size[0], img.size[1]), score=0.0, landmarks=None)]

        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        rows, faces_state = [], []
        for i, face_obj in enumerate(faces[:8]):
            tilt = eye_tilt_angle(face_obj) if align_enabled else None
            aligned_used = tilt is not None and 2.0 < abs(tilt) <= 35.0
            g = crop_face(img, face_obj, align=align_enabled)
            x, prob = classify(g)
            k = int(prob.argmax())
            _draw_face_box(draw, i, face_obj.box, k, prob, classes, tr, font)
            rows.append([i + 1, tr[k], f"%{prob[k]*100:.1f}"] + [f"{p*100:.1f}" for p in prob])
            faces_state.append({
                "label": f"Yüz {i+1}: {tr[k]} (%{prob[k]*100:.1f})",
                "face_gray": g,
                "x_tensor": x,
                "prob": prob,
                "pred_idx": k,
                "score": face_obj.score,
                "aligned_used": aligned_used,
            })

        main = faces_state[0]
        g, x, prob, k = main["face_gray"], main["x_tensor"], main["prob"], main["pred_idx"]
        target_cls = tr.index(cls_choice) if cls_choice in tr else k
        heat = cam(x, target_cls)

        if any(f["aligned_used"] for f in faces_state):
            align_txt = "Uygulandı"
        elif align_enabled and used_detector == "YuNet":
            align_txt = "Açık (yüz zaten düz)"
        else:
            align_txt = "Kapalı"
        cam_txt = f"Ensemble Grad-CAM ({cam.n_members} model)" if cam.n_members > 1 else "Grad-CAM"
        verdict_html = _render_verdict_result(
            tr[k],
            COLORS.get(classes[k], (99, 102, 241)),
            float(prob[k]),
            float(threshold),
            len(faces) if not note else 0,
            used_detector,
            align_txt,
            cam_txt,
            no_face_warning=bool(note),
        )
        choices = [f["label"] for f in faces_state]
        return (
            annotated,
            {t: float(p) for t, p in zip(tr, prob)},
            g.resize((240, 240), Image.BICUBIC),
            overlay_cam(g, heat),
            verdict_html,
            rows,
            faces_state,
            gr.update(choices=choices, value=choices[0]),
        )

    def update_inspect(faces_state, face_choice, cls_choice):
        if not faces_state:
            return gr.update(), gr.update(), gr.update()
        entry = next((f for f in faces_state if f["label"] == face_choice), faces_state[0])
        target_cls = tr.index(cls_choice) if cls_choice in tr else entry["pred_idx"]
        heat = cam(entry["x_tensor"], target_cls)
        return (
            {t: float(p) for t, p in zip(tr, entry["prob"])},
            entry["face_gray"].resize((240, 240), Image.BICUBIC),
            overlay_cam(entry["face_gray"], heat),
        )

    def analyze_video_ui(video_path, sample_fps, max_frames, detector_choice, align_enabled):
        try:
            det_key = "yunet" if (detector_choice or "").startswith("YuNet") else "haar"
            res = analyze_video(
                video_path,
                lambda g: classify(g)[1],
                classes,
                TR_NAMES,
                COLORS,
                detector=det_key,
                align=align_enabled,
                sample_fps=sample_fps,
                max_frames=int(max_frames),
            )
            fig = plot_emotion_timeline(res["times"], res["probs"], classes, TR_NAMES, COLORS)
            return _render_video_summary(res), fig, res["peak_gallery"], res["summary_rows"]
        except ValueError as e:
            return _render_verdict_error(str(e)), None, [], []
        except Exception as e:
            traceback.print_exc()
            return _render_verdict_error(f"Beklenmeyen hata: {type(e).__name__}: {e}"), None, [], []

    def stream_frame(frame, detector_choice, align_enabled, fast_mode, history):
        history = list(history or [])
        if frame is None:
            return gr.update(), gr.update(), gr.update(), history
        img = frame.convert("RGB")
        if max(img.size) > 640:
            img.thumbnail((640, 640))

        det_key = "yunet" if (detector_choice or "").startswith("YuNet") else "haar"
        faces, _ = detect_faces(img, detector=det_key)
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        use_tta = False if fast_mode else None

        prob_dict = None
        if faces:
            for i, face_obj in enumerate(faces[:4]):
                g = crop_face(img, face_obj, align=align_enabled)
                _, prob = classify(g, use_tta=use_tta)
                k = int(prob.argmax())
                _draw_face_box(draw, i, face_obj.box, k, prob, classes, tr, font)
                if i == 0:
                    now = time.monotonic()
                    history.append((now, prob))
                    history = [(t, p) for t, p in history if now - t <= 30.0][-60:]
                    prob_dict = {t: float(p) for t, p in zip(tr, prob)}

        fig = plot_live_history(history, classes, TR_NAMES, COLORS)
        return annotated, prob_dict, fig, history

    def clear_live():
        return [], plot_live_history([], classes, TR_NAMES, COLORS), None

    headers = ["Yüz", "Tahmin", "Güven"] + [f"{t} %" for t in tr]
    cam_label = f"Ensemble Grad-CAM ({cam.n_members} model)" if cam.n_members > 1 else "Grad-CAM"

    with gr.Blocks(title="Yüz İfadesinden Duygu Tanıma") as demo:
        faces_state = gr.State([])
        live_state = gr.State([])
        gr.HTML(hero_html)

        with gr.Tabs():
            with gr.Tab("Görsel Analizi"):
                with gr.Row():
                    with gr.Column(scale=5):
                        inp = gr.Image(
                            type="pil",
                            height=270,
                            label="Görsel Yükle / Kamera / Pano",
                            sources=["upload", "clipboard", "webcam"],
                        )
                        url = gr.Textbox(
                            label="İnternet Görsel Bağlantısı (URL)",
                            placeholder="https://.../yuz.jpg",
                        )
                        btn = gr.Button("Analiz Et", variant="primary", size="lg")
                        with gr.Accordion("Analiz Ayarları", open=False):
                            detector_choice = gr.Radio(
                                ["YuNet (Önerilen)", "Haar Cascade"],
                                value="YuNet (Önerilen)",
                                label="Yüz tespit modeli",
                            )
                            align_cb = gr.Checkbox(value=True, label="Göz hizalama (YuNet landmark)")
                            thr = gr.Slider(0.3, 0.9, 0.5, step=0.05, label="Kararsızlık uyarı eşiği")
                    with gr.Column(scale=7):
                        verdict = gr.HTML(
                            _render_verdict_empty(
                                "Analize hazır",
                                "Soldan bir görsel yükleyin veya URL girip Analiz Et butonuna tıklayın.",
                            )
                        )
                        annotated = gr.Image(height=280, label="Tespit Edilen Yüzler")
                        probs = gr.Label(num_top_classes=7, label="Duygu Olasılıkları")

                with gr.Group():
                    gr.HTML(
                        f'<div class="section-bar">'
                        f'<div class="section-bar-left">{_HEAT_ICON}<span>Ensemble Grad-CAM İncelemesi</span></div>'
                        '<div class="section-bar-sub">Modelin karar verirken odaklandığı yüz bölgesi</div></div>'
                    )
                    with gr.Row():
                        face_sel = gr.Dropdown(choices=[], value=None, label="İncelenen yüz")
                        cls_sel = gr.Dropdown(
                            choices=["Tahmin edilen sınıf"] + tr,
                            value="Tahmin edilen sınıf",
                            label="Grad-CAM hedef duygusu",
                        )
                    with gr.Row():
                        face = gr.Image(label="Modele Giren Yüz (48×48 Gri)", height=240)
                        heat = gr.Image(label=f"{cam_label} Isı Haritası", height=240)

                with gr.Accordion("Tüm Yüzler — Ayrıntılı Tablo", open=False):
                    table = gr.Dataframe(headers=headers, label="Tüm yüzler için ayrıntı", wrap=True)

                outs = [annotated, probs, face, heat, verdict, table, faces_state, face_sel]
                inps = [inp, url, thr, detector_choice, align_cb, cls_sel]
                btn.click(predict, inps, outs)
                url.submit(predict, inps, outs)
                face_sel.change(update_inspect, [faces_state, face_sel, cls_sel], [probs, face, heat])
                cls_sel.change(update_inspect, [faces_state, face_sel, cls_sel], [probs, face, heat])

            with gr.Tab("Video Analizi"):
                with gr.Row():
                    with gr.Column(scale=4):
                        v_inp = gr.Video(
                            sources=["upload", "webcam"],
                            height=260,
                            label="Video Yükle veya Kaydet",
                        )
                        v_btn = gr.Button("Videoyu Analiz Et", variant="primary", size="lg")
                        with gr.Accordion("Video Ayarları", open=False):
                            v_fps = gr.Slider(0.5, 5.0, value=1.0, step=0.5, label="Örnekleme (kare/saniye)")
                            v_max = gr.Slider(20, 240, value=90, step=10, label="En fazla analiz edilecek kare")
                            v_det = gr.Radio(
                                ["YuNet (Önerilen)", "Haar Cascade"],
                                value="YuNet (Önerilen)",
                                label="Yüz tespit modeli",
                            )
                            v_align = gr.Checkbox(value=True, label="Göz hizalama (YuNet landmark)")
                    with gr.Column(scale=8):
                        v_summary = gr.HTML(
                            _render_verdict_empty(
                                "Video zaman çizelgesi",
                                "Bir video seçip Videoyu Analiz Et butonuna tıklayarak duygu grafiğini oluşturun.",
                            )
                        )
                        v_plot = gr.Plot(label="Duygu Zaman Çizelgesi")
                        v_gallery = gr.Gallery(label="Öne Çıkan Duygu Kareleri", columns=4, height="auto")
                        v_table = gr.Dataframe(
                            headers=["Duygu", "Baskın Kare", "Baskın %", "Ort. Olasılık %"],
                            label="Duygu Dağılım Özeti",
                            wrap=True,
                        )
                v_btn.click(
                    analyze_video_ui,
                    [v_inp, v_fps, v_max, v_det, v_align],
                    [v_summary, v_plot, v_gallery, v_table],
                )

            with gr.Tab("Canlı Kamera"):
                with gr.Row():
                    with gr.Column(scale=5):
                        live_cam = gr.Image(sources=["webcam"], streaming=True, type="pil", label="Canlı Web Kamerası")
                        with gr.Accordion("Akış Ayarları", open=False):
                            live_det = gr.Radio(
                                ["YuNet (Önerilen)", "Haar Cascade"],
                                value="YuNet (Önerilen)",
                                label="Yüz tespit modeli",
                            )
                            live_align = gr.Checkbox(value=True, label="Göz hizalama")
                            live_fast = gr.Checkbox(value=True, label="Hızlı mod (TTA kapalı — CPU için önerilir)")
                        live_clear = gr.Button("Geçmişi Temizle", variant="secondary")
                    with gr.Column(scale=7):
                        live_out = gr.Image(label="Canlı Analiz")
                        live_probs = gr.Label(num_top_classes=7, label="Anlık Duygu Olasılıkları")
                        live_plot = gr.Plot(label="Son 30 Saniye Duygu Grafiği")
                live_cam.stream(
                    stream_frame,
                    [live_cam, live_det, live_align, live_fast, live_state],
                    [live_out, live_probs, live_plot, live_state],
                    stream_every=0.5,
                    show_progress="hidden",
                )
                live_clear.click(clear_live, None, [live_state, live_plot, live_probs])

        gr.HTML(
            '<div class="app-footer">'
            '<span>FER2013 Duygu Tanıma · Sıfırdan Artık Bağlantılı CNN</span>'
            '<span>OpenCV YuNet + Ensemble Grad-CAM</span>'
            '</div>'
        )

    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    v2 = ROOT / "outputs" / "kendi_cnn_v2" / "model.pt"
    ap.add_argument("--model", default=str(v2 if v2.exists() else ROOT / "outputs" / "kendi_cnn" / "model.pt"))
    ap.add_argument("--share", action="store_true", help="geçici herkese açık bağlantı oluşturur")
    a = ap.parse_args()
    build_ui(a.model).launch(
        share=a.share,
        inbrowser=True,
        show_error=True,
        theme=THEME,
        css=CUSTOM_CSS,
        footer_links=[],
    )
