"""Yüz tespiti (OpenCV YuNet + Haar Cascade yedek) ve göz noktalarına göre yüz hizalama."""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YUNET_PATH = ROOT / "assets" / "face_detection_yunet_2023mar.onnx"

_YUNET_CACHE: dict[tuple[str, float], cv2.FaceDetectorYN | None] = {}
_HAAR_CACHE: list[cv2.CascadeClassifier | None] = []


@dataclass
class DetectedFace:
    """Tespit edilen yüz kutusu, güven skoru ve varsa 5 yüz işareti (landmark)."""
    box: tuple[int, int, int, int]
    score: float
    landmarks: dict[str, tuple[float, float]] | None = None


def _ascii_safe_path(src: Path, cache_name: str) -> Path | None:
    """OpenCV C++ yükleyicileri Windows'ta Türkçe karakter içeren yollarda (ör. 'Masaüstü')
    başarısız olabildiği için dosyayı gerektiğinde ASCII bir geçici klasöre kopyalar."""
    if not src.exists():
        return None
    if str(src).isascii():
        return src
    data = src.read_bytes()
    candidates = [
        Path(tempfile.gettempdir()),
        Path(os.environ.get("PUBLIC", "C:/Users/Public")),
        Path(os.environ.get("SystemDrive", "C:") + "/"),
        ROOT,
    ]
    for d in candidates:
        try:
            if not str(d).isascii():
                continue
            dst = d / cache_name
            if not dst.exists() or dst.stat().st_size != len(data):
                dst.write_bytes(data)
            return dst
        except OSError:
            continue
    return None


def load_yunet(model_path: Path | None = None, score_threshold: float = 0.65):
    """OpenCV YuNet yüz tespit modelini yükler."""
    path = Path(model_path) if model_path else DEFAULT_YUNET_PATH
    key = (str(path), float(score_threshold))
    if key in _YUNET_CACHE:
        return _YUNET_CACHE[key]
    if not hasattr(cv2, "FaceDetectorYN"):
        _YUNET_CACHE[key] = None
        return None
    safe = _ascii_safe_path(path, "duygu_yunet_2023mar.onnx")
    if safe is None:
        _YUNET_CACHE[key] = None
        return None
    try:
        detector = cv2.FaceDetectorYN.create(
            str(safe), "", (320, 320),
            score_threshold=float(score_threshold),
            nms_threshold=0.3,
            top_k=5000,
        )
    except cv2.error:
        detector = None
    _YUNET_CACHE[key] = detector
    return detector


def load_haar_cascade():
    """Haar Cascade yüz bulucuyu yükler (YuNet yoksa veya seçilirse kullanılır)."""
    if _HAAR_CACHE:
        return _HAAR_CACHE[0]
    src = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(src))
    if not cascade.empty():
        _HAAR_CACHE.append(cascade)
        return cascade
    safe = _ascii_safe_path(src, "duygu_haarcascade_frontalface.xml")
    if safe is not None:
        cascade = cv2.CascadeClassifier(str(safe))
        if not cascade.empty():
            _HAAR_CACHE.append(cascade)
            return cascade
    _HAAR_CACHE.append(None)
    return None


def detect_faces(
    img: Image.Image,
    detector: str = "yunet",
    score_threshold: float = 0.65,
) -> tuple[list[DetectedFace], str]:
    """Görüntüdeki yüzleri büyükten küçüğe sıralı döndürür: (yüzler, kullanılan_dedektör)."""
    rgb = np.asarray(img.convert("RGB"))
    h_img, w_img = rgb.shape[:2]

    if detector == "yunet":
        yunet = load_yunet(score_threshold=score_threshold)
        if yunet is not None:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            yunet.setInputSize((w_img, h_img))
            _, raw = yunet.detect(bgr)
            faces: list[DetectedFace] = []
            if raw is not None:
                for row in raw:
                    x1 = max(0, int(round(row[0])))
                    y1 = max(0, int(round(row[1])))
                    x2 = min(w_img, int(round(row[0] + row[2])))
                    y2 = min(h_img, int(round(row[1] + row[3])))
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 16 or bh < 16:
                        continue
                    landmarks = {
                        "right_eye": (float(row[4]), float(row[5])),
                        "left_eye": (float(row[6]), float(row[7])),
                        "nose": (float(row[8]), float(row[9])),
                        "right_mouth": (float(row[10]), float(row[11])),
                        "left_mouth": (float(row[12]), float(row[13])),
                    }
                    faces.append(DetectedFace(box=(x1, y1, bw, bh), score=float(row[14]), landmarks=landmarks))
            faces.sort(key=lambda f: -f.box[2] * f.box[3])
            return faces, "YuNet"

    haar = load_haar_cascade()
    if haar is None:
        return [], "Yok"
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    min_side = max(30, int(min(gray.shape) * 0.08))
    raw_haar = haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(min_side, min_side))
    faces = [DetectedFace(box=tuple(map(int, box)), score=1.0, landmarks=None) for box in raw_haar]
    faces.sort(key=lambda f: -f.box[2] * f.box[3])
    return faces, "Haar Cascade"


def eye_tilt_angle(face: DetectedFace) -> float | None:
    """İki göz arasındaki eğim açısını (derece) hesaplar; landmark yoksa None döndürür."""
    if not face.landmarks:
        return None
    re_pt = face.landmarks.get("right_eye")
    le_pt = face.landmarks.get("left_eye")
    if re_pt is None or le_pt is None:
        return None
    p1, p2 = sorted([re_pt, le_pt], key=lambda p: p[0])
    if p2[0] - p1[0] < 1.0:
        return None
    return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))


def crop_face(
    img: Image.Image,
    face: DetectedFace,
    margin: float = 0.12,
    align: bool = True,
) -> Image.Image:
    """Yüzü %margin pay bırakarak kırpar; uygunsa göz noktalarına göre hizalayıp gri tona çevirir."""
    x, y, w, h = face.box
    rgb = np.asarray(img.convert("RGB"))
    h_img, w_img = rgb.shape[:2]

    angle = eye_tilt_angle(face) if align else None
    if angle is not None and 2.0 < abs(angle) <= 35.0:
        cx, cy = x + w / 2.0, y + h / 2.0
        mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        rgb = cv2.warpAffine(rgb, mat, (w_img, h_img), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        m = int(margin * w)
        x1 = max(0, int(round(cx - w / 2.0)) - m)
        y1 = max(0, int(round(cy - h / 2.0)) - m)
        x2 = min(w_img, int(round(cx + w / 2.0)) + m)
        y2 = min(h_img, int(round(cy + h / 2.0)) + m)
        return Image.fromarray(rgb[y1:y2, x1:x2]).convert("L")

    m = int(margin * w)
    x1, y1 = max(0, x - m), max(0, y - m)
    x2, y2 = min(w_img, x + w + m), min(h_img, y + h + m)
    return Image.fromarray(rgb[y1:y2, x1:x2]).convert("L")
