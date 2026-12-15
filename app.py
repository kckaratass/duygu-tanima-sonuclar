"""Duygu Tanıma Arayüzü (Gradio)
 
Görsel yükle / sürükle-bırak / yapıştır, internetten bir bağlantı (URL) gir veya web kamerasından çek.
Akış:
  1) OpenCV Haar Cascade ile görüntüdeki yüzler bulunur.
  2) Her yüz kırpılır, gri tonlamaya çevrilir, 48x48'e küçültülür (FER2013 formatı).
  3) Kendi yazdığımız CNN her yüz için 7 duygunun olasılığını verir.
  4) Grad-CAM ile modelin yüzün hangi bölgesine (göz, ağız, kaş...) bakarak karar verdiği gösterilir.
 
Çalıştırma:  python app.py   ->  tarayıcıda http://127.0.0.1:7860
"""
import argparse
import base64
import binascii
import html
import io
import os
import re
import tempfile
import traceback
from urllib.parse import urljoin
import json
from pathlib import Path
 
import cv2
import gradio as gr
import matplotlib
import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import transforms
 
from src.data import TR_NAMES
from src.model import Ensemble, build_model
 
ROOT = Path(__file__).parent
def load_face_cascade():
    """Haar Cascade yüz bulucuyu yükler.
    Windows'ta OpenCV, Türkçe karakter (ör. 'Masaüstü') içeren yollardaki XML dosyasını açamaz ve
    boş bir sınıflandırıcı döndürür. Bu yüzden dosyayı ASCII bir klasöre kopyalayıp oradan yüklüyoruz."""
    src = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(src))
    if not cascade.empty():
        return cascade
    data = src.read_bytes()  # Python Unicode yolları sorunsuz okur
    candidates = [Path(tempfile.gettempdir()), Path(os.environ.get("PUBLIC", "C:/Users/Public")),
                  Path(os.environ.get("SystemDrive", "C:") + "/"), ROOT]
    for d in candidates:
        try:
            if not str(d).isascii():
                continue
            dst = d / "duygu_haarcascade_frontalface.xml"
            dst.write_bytes(data)
            cascade = cv2.CascadeClassifier(str(dst))
            if not cascade.empty():
                return cascade
        except OSError:
            continue
    print("[uyarı] Yüz bulucu yüklenemedi; görseller yüz bulunmadan tümüyle sınıflandırılacak.")
    return None
 
 
FACE_CASCADE = load_face_cascade()
COLORS = {"angry": (220, 50, 47), "disgust": (133, 153, 0), "fear": (108, 113, 196), "happy": (255, 193, 7),
          "neutral": (147, 161, 161), "sad": (38, 139, 210), "surprise": (211, 54, 130)}
 
 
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
    tf = transforms.Compose([transforms.Resize((ck["img_size"], ck["img_size"])), transforms.ToTensor(),
                             transforms.Normalize(ck["mean"], ck["std"])])
    return model, ck, tf
 
 
class GradCAM:
    """Grad-CAM: son evrişim bloğunun aktivasyonlarını, hedef sınıf skorunun bu aktivasyonlara göre
    gradyanlarının kanal ortalamasıyla ağırlıklandırır -> modelin karar verirken odaklandığı bölge."""
 
    def __init__(self, model):
        self.model, self.acts, self.grads = model, None, None
        layer = model.last_conv_block
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))
 
    def __call__(self, x, cls):
        self.model.zero_grad()
        logits = self.model(x)
        logits[0, cls].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).detach().numpy()
 
 
def overlay(gray: Image.Image, cam: np.ndarray, size=240, alpha=0.45):
    base = np.asarray(gray.convert("RGB").resize((size, size), Image.BICUBIC)) / 255.0
    cam_img = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) / 255.0
    heat = matplotlib.colormaps["jet"](cam_img)[..., :3]
    return Image.fromarray(((1 - alpha) * base + alpha * heat).clip(0, 1).__mul__(255).astype(np.uint8))
 
 
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/124.0 Safari/537.36",
    # AVIF bazı Pillow sürümlerinde açılamadığı için istenmiyor
    "Accept": "image/webp,image/png,image/jpeg,image/*;q=0.8,*/*;q=0.5",
    "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
}
 
 
def _open_image_bytes(data: bytes, ctype: str = "") -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise ValueError(f"Bağlantıdaki dosya görsel olarak açılamadı (içerik türü: {ctype or 'bilinmiyor'}). "
                         "Görsele sağ tıklayıp 'Resim adresini kopyala' ile doğrudan resim bağlantısını deneyin "
                         "ya da görseli indirip yükleyin.")
    return ImageOps.exif_transpose(img).convert("RGB")
 
 
def fetch_url(url: str) -> Image.Image:
    """İnternetten görsel indirir. Uzantısız bağlantıları (ör. Google Görseller küçük resimleri),
    data:image/...;base64 bağlantılarını ve resim yerine sayfa veren bağlantıları da dener."""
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
        # Resim değil bir web sayfası geldi: sayfanın paylaşım görselini (og:image) bulmayı dene
        m = re.search(r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)', r.text, re.I) or \
            re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image', r.text, re.I)
        if not m:
            raise ValueError("Bu bağlantı bir web sayfası, resim değil. Görsele sağ tıklayıp "
                             "'Resim adresini kopyala' ile doğrudan resim bağlantısını yapıştırın.")
        r = requests.get(urljoin(r.url, html.unescape(m.group(1))), headers=BROWSER_HEADERS, timeout=(8, 25))
        if r.status_code != 200:
            raise ValueError(f"Sayfadaki görsel indirilemedi (HTTP {r.status_code}).")
        ctype = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
    return _open_image_bytes(r.content, ctype)
 
 
def detect_faces(img: Image.Image):
    """Yüzleri bulur, (x, y, w, h) listesi döndürür (büyükten küçüğe)."""
    if FACE_CASCADE is None:
        return []
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    min_side = max(30, int(min(gray.shape) * 0.08))
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side))
    return sorted([tuple(map(int, f)) for f in faces], key=lambda f: -f[2] * f[3])
 
 
def crop_face(img: Image.Image, box, margin=0.12):
    """FER2013'teki gibi yüzü biraz pay bırakarak kare kırpar ve gri tonlamaya çevirir."""
    x, y, w, h = box
    m = int(margin * w)
    W, H = img.size
    return img.crop((max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m))).convert("L")
 
 
def build_ui(ckpt_path):
    model, ck, tf = load_model(ckpt_path)
    cam = GradCAM(model)
    classes = ck["classes"]
    tr = [TR_NAMES.get(c, c) for c in classes]
    info = ""
    mp = Path(ckpt_path).parent / "rapor" / "metrics.json"
    if mp.exists():
        mt = json.load(open(mp))["test"]
        info = (f"**FER2013 test kümesi (7.178 görsel) başarımı** · Doğruluk: {mt['accuracy']:.3f} · "
                f"Makro-F1: {mt['f1_macro']:.3f} · MCC: {mt['mcc']:.3f} · ROC-AUC: {mt['roc_auc_ovr_macro']:.3f}")
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
 
    def classify(face_gray):
        x = tf(face_gray).unsqueeze(0)
        with torch.no_grad():
            views = [x, torch.flip(x, dims=[3])] if ck.get("tta") else [x]  # test zamanı artırma
            prob = torch.stack([torch.softmax(model(v), 1) for v in views]).mean(0)[0].numpy()
        return x, prob
 
    def fail(msg):
        # Hata durumunda boş çıktılar + açıklayıcı mesaj (Gradio'nun genel "Hata" kutusu yerine)
        return None, None, None, None, f"### ⚠️ {msg}", []
 
    def predict(img, url, threshold):
        try:
            return _predict(img, url, threshold)
        except ValueError as e:
            return fail(str(e))
        except Exception as e:
            traceback.print_exc()
            return fail(f"Beklenmeyen hata: {type(e).__name__}: {e}")
 
    def _predict(img, url, threshold):
        if url and url.strip():
            img = fetch_url(url)
        if img is None:
            raise ValueError("Lütfen bir görsel yükleyin, bir görsel bağlantısı girin veya kameradan çekin.")
        img = img.convert("RGB")
        if min(img.size) < 300:  # küçük resimlerde (ör. arama küçük resimleri) yüz bulmayı kolaylaştır
            k = 300 / min(img.size)
            img = img.resize((round(img.size[0] * k), round(img.size[1] * k)), Image.BICUBIC)
        if max(img.size) > 1600:  # çok büyük görselleri küçült (hız için)
            img.thumbnail((1600, 1600))
        faces = detect_faces(img)
        note = ""
        if not faces:
            note = ("\n\n### ⚠️ Görselde yüz bulunamadı\nTüm görsel tek bir yüz gibi sınıflandırıldı, bu yüzden "
                    "sonuç güvenilir değil. Yüzün önden, net ve yeterince büyük göründüğü bir görsel deneyin.")
            faces = [(0, 0, img.size[0], img.size[1])]
 
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        rows, main = [], None
        for i, box in enumerate(faces[:8]):
            g = crop_face(img, box)
            x, prob = classify(g)
            k = int(prob.argmax())
            if main is None:
                main = (g, x, prob, k)
            col = COLORS.get(classes[k], (255, 255, 255))
            bx, by, bw, bh = box
            lw = max(2, bw // 40)
            draw.rectangle([bx, by, bx + bw, by + bh], outline=col, width=lw)
            label = f"{i+1}: {tr[k]} %{prob[k]*100:.0f}"
            tb = draw.textbbox((bx, by), label, font=font)
            draw.rectangle([bx, by - (tb[3] - tb[1]) - 8, bx + (tb[2] - tb[0]) + 8, by], fill=col)
            draw.text((bx + 4, by - (tb[3] - tb[1]) - 6), label, fill="black", font=font)
            rows.append([i + 1, tr[k], f"%{prob[k]*100:.1f}"] + [f"{p*100:.1f}" for p in prob])
 
        g, x, prob, k = main
        heat = cam(x.clone().requires_grad_(True), k)
        verdict = f"## En büyük yüz: **{tr[k]}**  (güven %{prob[k]*100:.1f})"
        if prob[k] < threshold:
            verdict += ("\n\n⚠️ Güven eşiğin altında: model bu yüz için kararsız. İfade belirsiz olabilir ya da "
                        "birden fazla duygu bir arada olabilir.")
        verdict += f"\n\nBulunan yüz sayısı: {len(faces) if not note else 0}" + note
        return (annotated, {t: float(p) for t, p in zip(tr, prob)},
                g.resize((240, 240), Image.BICUBIC), overlay(g, heat), verdict, rows)
 
    headers = ["Yüz", "Tahmin", "Güven"] + [f"{t} %" for t in tr]
    with gr.Blocks(title="Yüz İfadesinden Duygu Tanıma") as demo:
        gr.Markdown("# Yüz İfadesinden Duygu Tanıma\n"
                    f"Sıfırdan yazılmış artık bağlantılı CNN ({ck['n_params']:,} parametre"
                    f"{', ' + str(len(ck.get('state_dicts', [0]))) + ' modellik topluluk' if len(ck.get('state_dicts', [0])) > 1 else ''}), FER2013 ile eğitildi. "
                    f"Sınıflar: {', '.join(tr)}\n\n{info}")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Görsel yükle, sürükle-bırak, yapıştır veya kameradan çek",
                               sources=["upload", "clipboard", "webcam"])
                url = gr.Textbox(label="…ya da internetten görsel bağlantısı (URL)", placeholder="https://.../yuz.jpg")
                thr = gr.Slider(0.3, 0.9, 0.5, step=0.05, label="Kararsızlık uyarı eşiği")
                btn = gr.Button("Duyguyu tanı", variant="primary")
            with gr.Column(scale=1):
                verdict = gr.Markdown()
                annotated = gr.Image(label="Bulunan yüzler ve tahminler")
                probs = gr.Label(num_top_classes=7, label="En büyük yüz için duygu olasılıkları")
        with gr.Row():
            face = gr.Image(label="Modele giren yüz (48x48 gri, büyütülmüş)", height=260)
            heat = gr.Image(label="Grad-CAM: modelin baktığı bölge", height=260)
        table = gr.Dataframe(headers=headers, label="Tüm yüzler için ayrıntı", wrap=True)
        outs = [annotated, probs, face, heat, verdict, table]
        btn.click(predict, [inp, url, thr], outs)
        url.submit(predict, [inp, url, thr], outs)
    return demo
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    v2 = ROOT / "outputs" / "kendi_cnn_v2" / "model.pt"
    ap.add_argument("--model", default=str(v2 if v2.exists() else ROOT / "outputs" / "kendi_cnn" / "model.pt"))
    ap.add_argument("--share", action="store_true", help="geçici herkese açık bağlantı oluşturur")
    a = ap.parse_args()
    build_ui(a.model).launch(share=a.share, inbrowser=True, show_error=True)
 