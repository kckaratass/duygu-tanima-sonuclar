"""Video duygu zaman çizelgesi analizi ve canlı akış grafikleri."""
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.face import crop_face, detect_faces

try:
    _FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
except OSError:
    _FONT = ImageFont.load_default()


def _resolve_video_path(video_input) -> Path:
    if isinstance(video_input, dict):
        video_input = video_input.get("video") or video_input.get("path") or ""
    if not video_input:
        raise ValueError("Lütfen analiz için bir video yükleyin veya kameradan kaydedin.")
    p = Path(str(video_input))
    if not p.exists():
        raise ValueError("Video dosyası bulunamadı.")
    return p


def _annotate_peak(img: Image.Image, box, text: str, color: tuple[int, int, int]) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    bx, by, bw, bh = box
    lw = max(2, bw // 40)
    draw.rectangle([bx, by, bx + bw, by + bh], outline=color, width=lw)
    tb = draw.textbbox((bx, by), text, font=_FONT)
    top_y = max(0, by - (tb[3] - tb[1]) - 8)
    draw.rectangle([bx, top_y, bx + (tb[2] - tb[0]) + 8, top_y + (tb[3] - tb[1]) + 8], fill=color)
    draw.text((bx + 4, top_y + 2), text, fill="black", font=_FONT)
    return out


def analyze_video(
    video_path,
    classify_fn,
    classes: list[str],
    tr_names: dict[str, str],
    colors: dict[str, tuple[int, int, int]],
    detector: str = "yunet",
    align: bool = True,
    sample_fps: float = 1.0,
    max_frames: int = 90,
) -> dict:
    """Videodan örneklenen karelerdeki baskın yüzü sınıflandırıp zaman çizelgesi özeti üretir."""
    path = _resolve_video_path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Video açılamadı. Desteklenen bir format (ör. MP4, AVI, WebM) deneyin.")

    times: list[float] = []
    probs_list: list[np.ndarray] = []
    preds: list[int] = []
    peaks: dict[int, tuple[float, float, Image.Image]] = {}
    used_detector = "YuNet" if detector == "yunet" else "Haar Cascade"
    sampled = 0
    src_fps = 25.0
    total_frames = 0

    try:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        if raw_fps and not math.isnan(raw_fps) and raw_fps > 0:
            src_fps = float(raw_fps)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        step = max(1, int(round(src_fps / max(0.2, float(sample_fps)))))
        if total_frames > 0:
            step = max(step, math.ceil(total_frames / max(1, int(max_frames))))

        frame_idx = 0
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                if sampled >= int(max_frames):
                    break
                sampled += 1
                t = frame_idx / src_fps
                pil_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if max(pil_img.size) > 960:
                    pil_img.thumbnail((960, 960))

                faces, used_detector = detect_faces(pil_img, detector=detector)
                if faces:
                    face_obj = faces[0]
                    g = crop_face(pil_img, face_obj, align=align)
                    prob = np.asarray(classify_fn(g), dtype=np.float32)
                    pred_idx = int(prob.argmax())
                    conf = float(prob[pred_idx])
                    times.append(t)
                    probs_list.append(prob)
                    preds.append(pred_idx)

                    if pred_idx not in peaks or conf > peaks[pred_idx][0]:
                        cls_key = classes[pred_idx]
                        tr_lbl = tr_names.get(cls_key, cls_key)
                        col = colors.get(cls_key, (255, 255, 255))
                        ann = _annotate_peak(pil_img, face_obj.box, f"{tr_lbl} %{conf*100:.0f} ({t:.1f}s)", col)
                        peaks[pred_idx] = (conf, t, ann)
            frame_idx += 1
    finally:
        cap.release()

    duration = (total_frames / src_fps) if total_frames > 0 else (times[-1] if times else 0.0)
    probs_arr = np.stack(probs_list) if probs_list else np.empty((0, len(classes)), dtype=np.float32)

    summary_rows = []
    for ci, c in enumerate(classes):
        cnt = sum(1 for p in preds if p == ci)
        ratio = (cnt / len(preds) * 100.0) if preds else 0.0
        avg_p = (float(probs_arr[:, ci].mean()) * 100.0) if len(probs_arr) else 0.0
        summary_rows.append([tr_names.get(c, c), cnt, f"%{ratio:.1f}", f"%{avg_p:.1f}", avg_p])
    summary_rows.sort(key=lambda r: (-r[1], -r[4]))
    summary_rows = [r[:4] for r in summary_rows]

    if preds:
        counts = np.bincount(preds, minlength=len(classes))
        dom_idx = int(counts.argmax())
        dominant_emotion = tr_names.get(classes[dom_idx], classes[dom_idx])
        dominant_ratio = float(counts[dom_idx] / len(preds))
    else:
        dominant_emotion = "Yok"
        dominant_ratio = 0.0

    peak_gallery = [
        (img_p, f"{tr_names.get(classes[ci], classes[ci])} · {t_p:.1f}s (%{conf_p*100:.0f})")
        for ci, (conf_p, t_p, img_p) in sorted(peaks.items(), key=lambda kv: kv[1][1])
    ]

    return {
        "times": times,
        "probs": probs_arr,
        "preds": preds,
        "duration": float(duration),
        "src_fps": float(src_fps),
        "sampled": int(sampled),
        "detected": int(len(preds)),
        "used_detector": used_detector,
        "dominant_emotion": dominant_emotion,
        "dominant_ratio": dominant_ratio,
        "summary_rows": summary_rows,
        "peak_gallery": peak_gallery,
    }


def _rgb01(color: tuple[int, int, int]) -> tuple[float, float, float]:
    return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)


def plot_emotion_timeline(
    times: list[float],
    probs: np.ndarray,
    classes: list[str],
    tr_names: dict[str, str],
    colors: dict[str, tuple[int, int, int]],
    title: str = "Duygu Zaman Çizelgesi",
) -> Figure:
    """Video boyunca tüm duygu olasılıklarını ve baskın duygu şeridini çizer."""
    fig = Figure(figsize=(9.2, 4.5), dpi=120)
    if len(times) == 0:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Videoda yüz tespit edilemedi", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        return fig

    gs = fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.28)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    t_arr = np.asarray(times, dtype=np.float32)
    marker = "o" if len(t_arr) <= 35 else None
    for ci, c in enumerate(classes):
        col = _rgb01(colors.get(c, (128, 128, 128)))
        ax1.plot(
            t_arr,
            probs[:, ci] * 100.0,
            label=tr_names.get(c, c),
            color=col,
            linewidth=1.9,
            marker=marker,
            markersize=3.5,
        )

    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Olasılık (%)")
    ax1.set_title(title)
    ax1.grid(alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.5, frameon=False)

    preds = probs.argmax(axis=1)
    for i, pred_idx in enumerate(preds):
        if len(t_arr) == 1:
            t0, t1 = max(0.0, float(t_arr[0]) - 0.5), float(t_arr[0]) + 0.5
        else:
            t0 = float(t_arr[0]) if i == 0 else float((t_arr[i - 1] + t_arr[i]) / 2.0)
            t1 = float(t_arr[-1]) if i == len(t_arr) - 1 else float((t_arr[i] + t_arr[i + 1]) / 2.0)
        col = _rgb01(colors.get(classes[int(pred_idx)], (128, 128, 128)))
        ax2.axvspan(t0, t1, color=col, alpha=0.88)

    ax2.set_yticks([])
    ax2.set_ylabel("Baskın", fontsize=9)
    ax2.set_xlabel("Zaman (saniye)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.08, right=0.82, top=0.90, bottom=0.14)
    return fig


def plot_live_history(
    history: list[tuple[float, np.ndarray]],
    classes: list[str],
    tr_names: dict[str, str],
    colors: dict[str, tuple[int, int, int]],
    window_sec: float = 30.0,
) -> Figure:
    """Canlı kamera akışındaki son window_sec saniyelik duygu olasılıklarını çizer."""
    fig = Figure(figsize=(7.2, 3.2), dpi=110)
    if not history:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Kameradan yüz bekleniyor…", ha="center", va="center", fontsize=11)
        ax.set_axis_off()
        return fig

    ax = fig.add_subplot(111)
    t_now = history[-1][0]
    rel_t = np.asarray([t - t_now for t, _ in history], dtype=np.float32)
    probs = np.stack([p for _, p in history])

    for ci, c in enumerate(classes):
        col = _rgb01(colors.get(c, (128, 128, 128)))
        ax.plot(rel_t, probs[:, ci] * 100.0, label=tr_names.get(c, c), color=col, linewidth=1.8)

    ax.set_xlim(-float(window_sec), 0.5)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Zaman (0 = şimdi, saniye)")
    ax.set_ylabel("Olasılık (%)")
    ax.set_title("Son 30 Saniye Duygu Eğrisi")
    ax.grid(alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.10, right=0.78, top=0.88, bottom=0.18)
    return fig
