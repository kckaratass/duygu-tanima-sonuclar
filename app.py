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

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

CUSTOM_CSS = """
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 20px 24px 36px !important;
}
.hero-card {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.10) 0%, rgba(14, 165, 233, 0.08) 100%);
    background-color: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 18px;
    padding: 22px 26px;
    margin-bottom: 16px;
}
.hero-pill {
    display: inline-block;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.02em;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.12);
    color: #4338ca;
    border: 1px solid rgba(99, 102, 241, 0.28);
    margin-bottom: 10px;
}
.dark .hero-pill, body.dark .hero-pill {
    color: #a5b4fc;
    background: rgba(99, 102, 241, 0.20);
    border-color: rgba(165, 180, 252, 0.30);
}
.hero-title {
    margin: 0 0 6px 0;
    font-size: 28px;
    font-weight: 750;
    line-height: 1.2;
    color: var(--body-text-color);
}
.hero-sub {
    margin: 0;
    font-size: 14px;
    line-height: 1.5;
    color: var(--body-text-color-subdued);
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-top: 16px;
}
@media (max-width: 760px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.kpi-card {
    background: var(--background-fill-primary);
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 12px 14px;
}
.kpi-val {
    font-size: 20px;
    font-weight: 700;
    color: #4338ca;
    line-height: 1.2;
}
.dark .kpi-val, body.dark .kpi-val {
    color: #a5b4fc;
}
.kpi-lbl {
    font-size: 12px;
    color: var(--body-text-color-subdued);
    margin-top: 3px;
}
.section-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--body-text-color);
    margin: 2px 0 6px 0;
}
.app-footer {
    margin-top: 18px;
    padding-top: 14px;
    border-top: 1px solid var(--border-color-primary);
    text-align: center;
    font-size: 12.5px;
    color: var(--body-text-color-subdued);
}
"""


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
    hero_html = f"""
    <div class="hero-card">
      <div class="hero-pill">FER2013 · Sıfırdan Eğitim · OpenCV YuNet · Ensemble Grad-CAM</div>
      <h1 class="hero-title">Yüz İfadesinden Duygu Tanıma</h1>
      <p class="hero-sub">
        Önceden eğitilmiş ağırlık kullanmadan sıfırdan eğitilmiş artık bağlantılı CNN
        (<b>{ck['n_params']:,}</b> parametre/model · <b>{ens_txt}{tta_txt}</b>).
        Sınıflar: {', '.join(tr)}
      </p>
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-val">{acc_str}</div>
          <div class="kpi-lbl">Test Doğruluğu (7.178 görsel)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-val">{f1_str}</div>
          <div class="kpi-lbl">Makro-F1 Skoru</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-val">{auc_str}</div>
          <div class="kpi-lbl">Makro ROC-AUC</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-val">{ens_txt}{tta_txt}</div>
          <div class="kpi-lbl">Çıkarım Yapısı</div>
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
        return None, None, None, None, f"### ⚠️ {msg}", [], [], gr.update(choices=[], value=None)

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
        cam_txt = f"Ensemble Grad-CAM ({cam.n_members} model ortalaması)" if cam.n_members > 1 else "Grad-CAM"

        verdict = f"## En büyük yüz: **{tr[k]}**  (güven %{prob[k]*100:.1f})"
        if prob[k] < threshold:
            verdict += (
                "\n\n⚠️ Güven eşiğin altında: model bu yüz için kararsız. İfade belirsiz olabilir ya da "
                "birden fazla duygu bir arada olabilir."
            )
        verdict += (
            f"\n\nBulunan yüz sayısı: {len(faces) if not note else 0} · "
            f"Dedektör: **{used_detector}** · Göz hizalama: **{align_txt}** · Açıklama: **{cam_txt}**"
            + note
        )
        choices = [f["label"] for f in faces_state]
        return (
            annotated,
            {t: float(p) for t, p in zip(tr, prob)},
            g.resize((240, 240), Image.BICUBIC),
            overlay_cam(g, heat),
            verdict,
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
            if res["detected"] == 0:
                summary = (
                    f"### ⚠️ Videoda yüz bulunamadı\n"
                    f"Süre: **{res['duration']:.1f}s** · Örneklenen kare: **{res['sampled']}** · "
                    f"Dedektör: **{res['used_detector']}**"
                )
            else:
                summary = (
                    f"## Baskın duygu: **{res['dominant_emotion']}** "
                    f"(karelerin %{res['dominant_ratio']*100:.1f}'i)\n\n"
                    f"Süre: **{res['duration']:.1f}s** · Örneklenen kare: **{res['sampled']}** · "
                    f"Yüz bulunan: **{res['detected']}** · Dedektör: **{res['used_detector']}**"
                )
            return summary, fig, res["peak_gallery"], res["summary_rows"]
        except ValueError as e:
            return f"### ⚠️ {e}", None, [], []
        except Exception as e:
            traceback.print_exc()
            return f"### ⚠️ Beklenmeyen hata: {type(e).__name__}: {e}", None, [], []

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
            with gr.Tab("🖼️ Görsel / Fotoğraf"):
                with gr.Row():
                    with gr.Column(scale=5):
                        inp = gr.Image(
                            type="pil",
                            height=270,
                            label="Görsel yükle, sürükle-bırak, yapıştır veya kameradan çek",
                            sources=["upload", "clipboard", "webcam"],
                        )
                        url = gr.Textbox(
                            label="…ya da internetten görsel bağlantısı (URL)",
                            placeholder="https://.../yuz.jpg",
                        )
                        btn = gr.Button("✨ Duyguyu Tanı", variant="primary", size="lg")
                        with gr.Accordion("⚙️ Analiz Ayarları", open=False):
                            detector_choice = gr.Radio(
                                ["YuNet (Önerilen)", "Haar Cascade"],
                                value="YuNet (Önerilen)",
                                label="Yüz tespit modeli",
                            )
                            align_cb = gr.Checkbox(value=True, label="Göz hizalama (YuNet landmark)")
                            thr = gr.Slider(0.3, 0.9, 0.5, step=0.05, label="Kararsızlık uyarı eşiği")
                    with gr.Column(scale=7):
                        verdict = gr.Markdown(
                            "_Analiz için soldan bir görsel yükleyin veya bağlantı girip **✨ Duyguyu Tanı** butonuna tıklayın._"
                        )
                        annotated = gr.Image(height=290, label="Bulunan yüzler ve tahminler")
                        probs = gr.Label(num_top_classes=7, label="Seçili yüz için duygu olasılıkları")

                with gr.Group():
                    gr.HTML('<div class="section-title" style="padding: 8px 12px 0;">🔍 Açıklanabilirlik — Ensemble Grad-CAM İncelemesi</div>')
                    with gr.Row():
                        face_sel = gr.Dropdown(choices=[], value=None, label="İncelenen yüz")
                        cls_sel = gr.Dropdown(
                            choices=["Tahmin edilen sınıf"] + tr,
                            value="Tahmin edilen sınıf",
                            label="Grad-CAM hedef duygusu",
                        )
                    with gr.Row():
                        face = gr.Image(label="Modele giren yüz (48x48 gri, büyütülmüş)", height=240)
                        heat = gr.Image(label=f"{cam_label}: modelin baktığı bölge", height=240)

                with gr.Accordion("📊 Tüm Yüzler İçin Ayrıntılı Tablo", open=False):
                    table = gr.Dataframe(headers=headers, label="Tüm yüzler için ayrıntı", wrap=True)

                outs = [annotated, probs, face, heat, verdict, table, faces_state, face_sel]
                inps = [inp, url, thr, detector_choice, align_cb, cls_sel]
                btn.click(predict, inps, outs)
                url.submit(predict, inps, outs)
                face_sel.change(update_inspect, [faces_state, face_sel, cls_sel], [probs, face, heat])
                cls_sel.change(update_inspect, [faces_state, face_sel, cls_sel], [probs, face, heat])

            with gr.Tab("🎬 Video Analizi"):
                with gr.Row():
                    with gr.Column(scale=4):
                        v_inp = gr.Video(
                            sources=["upload", "webcam"],
                            height=260,
                            label="Video yükle veya kameradan kaydet",
                        )
                        v_btn = gr.Button("🎬 Videoyu Analiz Et", variant="primary", size="lg")
                        with gr.Accordion("⚙️ Video Ayarları", open=False):
                            v_fps = gr.Slider(0.5, 5.0, value=1.0, step=0.5, label="Örnekleme (kare/saniye)")
                            v_max = gr.Slider(20, 240, value=90, step=10, label="En fazla analiz edilecek kare")
                            v_det = gr.Radio(
                                ["YuNet (Önerilen)", "Haar Cascade"],
                                value="YuNet (Önerilen)",
                                label="Yüz tespit modeli",
                            )
                            v_align = gr.Checkbox(value=True, label="Göz hizalama (YuNet landmark)")
                    with gr.Column(scale=8):
                        v_summary = gr.Markdown(
                            "_Bir video yükleyip **🎬 Videoyu Analiz Et** butonuna tıklayarak zaman çizelgesi oluşturun._"
                        )
                        v_plot = gr.Plot(label="Duygu zaman çizelgesi")
                        v_gallery = gr.Gallery(label="Öne çıkan duygu kareleri", columns=4, height="auto")
                        v_table = gr.Dataframe(
                            headers=["Duygu", "Baskın Kare", "Baskın %", "Ort. Olasılık %"],
                            label="Duygu dağılım özeti",
                            wrap=True,
                        )
                v_btn.click(
                    analyze_video_ui,
                    [v_inp, v_fps, v_max, v_det, v_align],
                    [v_summary, v_plot, v_gallery, v_table],
                )

            with gr.Tab("📹 Canlı Kamera (Akış)"):
                with gr.Row():
                    with gr.Column(scale=5):
                        live_cam = gr.Image(sources=["webcam"], streaming=True, type="pil", label="Canlı web kamerası")
                        with gr.Accordion("⚙️ Akış Ayarları", open=False):
                            live_det = gr.Radio(
                                ["YuNet (Önerilen)", "Haar Cascade"],
                                value="YuNet (Önerilen)",
                                label="Yüz tespit modeli",
                            )
                            live_align = gr.Checkbox(value=True, label="Göz hizalama")
                            live_fast = gr.Checkbox(value=True, label="Hızlı mod (TTA kapalı — CPU için önerilir)")
                        live_clear = gr.Button("🗑️ Geçmişi Temizle", variant="secondary")
                    with gr.Column(scale=7):
                        live_out = gr.Image(label="Canlı analiz")
                        live_probs = gr.Label(num_top_classes=7, label="Anlık duygu olasılıkları")
                        live_plot = gr.Plot(label="Son 30 saniye duygu grafiği")
                live_cam.stream(
                    stream_frame,
                    [live_cam, live_det, live_align, live_fast, live_state],
                    [live_out, live_probs, live_plot, live_state],
                    stream_every=0.5,
                    show_progress="hidden",
                )
                live_clear.click(clear_live, None, [live_state, live_plot, live_probs])

        gr.HTML(
            '<div class="app-footer">FER2013 Duygu Tanıma · Sıfırdan Artık Bağlantılı CNN · '
            'OpenCV YuNet + Ensemble Grad-CAM</div>'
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
    )
