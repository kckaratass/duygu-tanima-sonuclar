"""Duygu Tanıma Arayüzü (Gradio)

Görsel yükle / sürükle-bırak / yapıştır, internetten bir bağlantı (URL) gir veya web kamerasından çek.
Akış:
  1) OpenCV YuNet (veya seçilirse Haar Cascade) ile görüntüdeki yüzler ve yüz işaretleri bulunur.
  2) Her yüz göz noktalarına göre hizalanır, kırpılır, gri tonlamaya çevrilir, 48x48'e küçültülür (FER2013 formatı).
  3) Kendi yazdığımız CNN (veya 3'lü ensemble + TTA) her yüz için 7 duygunun olasılığını verir.
  4) Ensemble Grad-CAM ile seçilen yüz ve duygu için modelin odaklandığı bölge gösterilir.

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


def build_ui(ckpt_path):
    model, ck, tf = load_model(ckpt_path)
    cam = GradCAM(model)
    classes = ck["classes"]
    tr = [TR_NAMES.get(c, c) for c in classes]
    info = ""
    mp = Path(ckpt_path).parent / "rapor" / "metrics.json"
    if mp.exists():
        mt = json.load(open(mp, encoding="utf-8"))["test"]
        info = (
            f"**FER2013 test kümesi (7.178 görsel) başarımı** · Doğruluk: {mt['accuracy']:.3f} · "
            f"Makro-F1: {mt['f1_macro']:.3f} · MCC: {mt['mcc']:.3f} · ROC-AUC: {mt['roc_auc_ovr_macro']:.3f}"
        )
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    def classify(face_gray):
        x = tf(face_gray).unsqueeze(0)
        with torch.no_grad():
            views = [x, torch.flip(x, dims=[3])] if ck.get("tta") else [x]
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
            col = COLORS.get(classes[k], (255, 255, 255))
            bx, by, bw, bh = face_obj.box
            lw = max(2, bw // 40)
            draw.rectangle([bx, by, bx + bw, by + bh], outline=col, width=lw)
            label = f"{i+1}: {tr[k]} %{prob[k]*100:.0f}"
            tb = draw.textbbox((bx, by), label, font=font)
            top_y = max(0, by - (tb[3] - tb[1]) - 8)
            draw.rectangle([bx, top_y, bx + (tb[2] - tb[0]) + 8, top_y + (tb[3] - tb[1]) + 8], fill=col)
            draw.text((bx + 4, top_y + 2), label, fill="black", font=font)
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

    headers = ["Yüz", "Tahmin", "Güven"] + [f"{t} %" for t in tr]
    cam_label = f"Ensemble Grad-CAM ({cam.n_members} model)" if cam.n_members > 1 else "Grad-CAM"

    with gr.Blocks(title="Yüz İfadesinden Duygu Tanıma") as demo:
        faces_state = gr.State([])
        gr.Markdown(
            "# Yüz İfadesinden Duygu Tanıma\n"
            f"Sıfırdan yazılmış artık bağlantılı CNN ({ck['n_params']:,} parametre"
            f"{', ' + str(len(ck.get('state_dicts', [0]))) + ' modellik topluluk' if len(ck.get('state_dicts', [0])) > 1 else ''}), FER2013 ile eğitildi. "
            f"Sınıflar: {', '.join(tr)}\n\n{info}"
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(
                    type="pil",
                    label="Görsel yükle, sürükle-bırak, yapıştır veya kameradan çek",
                    sources=["upload", "clipboard", "webcam"],
                )
                url = gr.Textbox(label="…ya da internetten görsel bağlantısı (URL)", placeholder="https://.../yuz.jpg")
                with gr.Row():
                    detector_choice = gr.Radio(
                        ["YuNet (Önerilen)", "Haar Cascade"],
                        value="YuNet (Önerilen)",
                        label="Yüz tespit modeli",
                    )
                    align_cb = gr.Checkbox(value=True, label="Göz hizalama (YuNet landmark)")
                thr = gr.Slider(0.3, 0.9, 0.5, step=0.05, label="Kararsızlık uyarı eşiği")
                btn = gr.Button("Duyguyu tanı", variant="primary")
            with gr.Column(scale=1):
                verdict = gr.Markdown()
                annotated = gr.Image(label="Bulunan yüzler ve tahminler")
                probs = gr.Label(num_top_classes=7, label="Seçili yüz için duygu olasılıkları")
        with gr.Row():
            face_sel = gr.Dropdown(choices=[], value=None, label="İncelenen yüz")
            cls_sel = gr.Dropdown(
                choices=["Tahmin edilen sınıf"] + tr,
                value="Tahmin edilen sınıf",
                label="Grad-CAM hedef duygusu",
            )
        with gr.Row():
            face = gr.Image(label="Modele giren yüz (48x48 gri, büyütülmüş)", height=260)
            heat = gr.Image(label=f"{cam_label}: modelin baktığı bölge", height=260)
        table = gr.Dataframe(headers=headers, label="Tüm yüzler için ayrıntı", wrap=True)

        outs = [annotated, probs, face, heat, verdict, table, faces_state, face_sel]
        inps = [inp, url, thr, detector_choice, align_cb, cls_sel]
        btn.click(predict, inps, outs)
        url.submit(predict, inps, outs)
        face_sel.change(update_inspect, [faces_state, face_sel, cls_sel], [probs, face, heat])
        cls_sel.change(update_inspect, [faces_state, face_sel, cls_sel], [probs, face, heat])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    v2 = ROOT / "outputs" / "kendi_cnn_v2" / "model.pt"
    ap.add_argument("--model", default=str(v2 if v2.exists() else ROOT / "outputs" / "kendi_cnn" / "model.pt"))
    ap.add_argument("--share", action="store_true", help="geçici herkese açık bağlantı oluşturur")
    a = ap.parse_args()
    build_ui(a.model).launch(share=a.share, inbrowser=True, show_error=True)
