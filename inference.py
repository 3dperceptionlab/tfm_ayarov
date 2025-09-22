# -*- coding: utf-8 -*-
"""
Inference pipeline: YOLOv8 (обнаружение птиц) + 3D ResNet-18 (распознавание действий).
Модели кэшируются при первом запуске. Выходное видео автоматически перекодируется в H.264 + AAC.
"""

import os
import math
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.video as video_models
from ultralytics import YOLO


# -----------------------------
# 0) Config
# -----------------------------
class ClipConfig:
    def __init__(self, num_frames=16, resize_shorter=128, crop_size=112, bbox_pad=0.10):
        self.num_frames = num_frames
        self.resize_shorter = resize_shorter
        self.crop_size = crop_size
        self.bbox_pad = bbox_pad


CFG = ClipConfig(num_frames=16, resize_shorter=128, crop_size=112, bbox_pad=0.10)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

YOLO_WEIGHTS = os.getenv("YOLO_WEIGHTS", os.path.join("weights", "yolov8m.pt"))
ACTION_WEIGHTS = os.getenv("ACTION_WEIGHTS", os.path.join("weights", "bird_action_model.pth"))
BEHAVIORS_CSV = os.getenv("BEHAVIORS_CSV", os.path.join("weights", "behaviors_ID.csv"))

CONF_THRES = 0.25
IOU_THRES = 0.5
EMA_ALPHA = 0.6
TRACK_FORGET = 60


# -----------------------------
# 1) Хелперы
# -----------------------------
def crop_with_bbox(img: np.ndarray, bbox: Tuple[float, float, float, float], pad: float) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1p = max(0, int(math.floor(x1 - pad * bw)))
    y1p = max(0, int(math.floor(y1 - pad * bh)))
    x2p = min(w, int(math.ceil(x2 + pad * bw)))
    y2p = min(h, int(math.ceil(y2 + pad * bh)))
    crop = img[y1p:y2p, x1p:x2p]
    return crop if crop.size > 0 else img


def resize_shorter(img: np.ndarray, shorter: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h < w:
        new_h, new_w = shorter, int(w * shorter / h)
    else:
        new_w, new_h = shorter, int(h * shorter / w)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    h, w = img.shape[:2]
    ch, cw = min(size, h), min(size, w)
    y1, x1 = (h - ch) // 2, (w - cw) // 2
    return img[y1:y1 + ch, x1:x1 + cw]


def to_tensor_clip(frames: List[np.ndarray]) -> torch.Tensor:
    arr = np.stack(frames).astype(np.float32) / 255.0  # T,H,W,3
    arr = np.transpose(arr, (3, 0, 1, 2))  # C,T,H,W
    return torch.from_numpy(arr)


def convert_to_h264(in_path: str, out_path: str) -> bool:
    """Перекодировать видео в H.264 + AAC для браузеров (faststart)."""
    try:
        # Проверяем существование ffmpeg
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        if result.returncode != 0:
            print("[WARNING] ffmpeg not found, using original video")
            return False

        tmp_out = out_path + ".tmp.mp4"
        cmd = [
            "ffmpeg", "-y", "-i", in_path,
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            "-loglevel", "error",  # Меньше вывода
            tmp_out
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and os.path.exists(tmp_out):
            os.replace(tmp_out, out_path)
            return True
        else:
            print(f"[WARNING] H.264 conversion failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"[WARNING] Video conversion failed: {e}")
        return False


# -----------------------------
# 2) Модель действий и метки
# -----------------------------
def load_behavior_labels(csv_path: str) -> Dict[int, str]:
    if not os.path.exists(csv_path):
        print(f"[WARNING] Behaviors CSV not found: {csv_path}")
        # Возвращаем дефолтные метки
        return {
            0: "flying",
            1: "feeding",
            2: "standing",
            3: "walking",
            4: "drinking",
            5: "preening",
            6: "other"
        }

    try:
        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]
        if "activity" in df.columns and "id" in df.columns:
            return {int(row["id"]): str(row["activity"]) for _, row in df.iterrows()}
        return {int(row.iloc[1]): str(row.iloc[0]) for _, row in df.iterrows()}
    except Exception as e:
        print(f"[WARNING] Error loading behaviors: {e}")
        return {i: f"action_{i}" for i in range(7)}


def build_action_model(num_classes: int) -> nn.Module:
    try:
        model = video_models.r3d_18(weights=None)  # torchvision ≥ 0.15
    except TypeError:
        model = video_models.r3d_18(pretrained=False)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def load_action_weights(model: nn.Module, path: str) -> nn.Module:
    if not os.path.exists(path):
        print(f"[WARNING] Action model weights not found: {path}")
        return model

    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" in state:
            state = state["state_dict"]
        new_state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(new_state, strict=False)
    except Exception as e:
        print(f"[WARNING] Error loading action weights: {e}")
    return model


# -----------------------------
# 3) Трек состояния
# -----------------------------
@dataclass
class TrackState:
    buffer: deque
    prob_ema: Optional[np.ndarray] = None
    last_seen: int = 0
    last_pred_id: Optional[int] = None
    last_pred_p: float = 0.0


# -----------------------------
# 4) Кэш моделей
# -----------------------------
_yolo_model = None
_action_model = None
_id_to_activity = None


def _load_models():
    global _yolo_model, _action_model, _id_to_activity

    if _yolo_model is None:
        print("[+] Loading YOLOv8...")
        if not os.path.exists(YOLO_WEIGHTS):
            print(f"[INFO] Downloading YOLOv8 weights...")
            _yolo_model = YOLO("yolov8m.pt")  # Автоматически скачает
        else:
            _yolo_model = YOLO(YOLO_WEIGHTS)

    if _id_to_activity is None:
        _id_to_activity = load_behavior_labels(BEHAVIORS_CSV)

    if _action_model is None and os.path.exists(ACTION_WEIGHTS):
        print("[+] Loading action model...")
        _action_model = build_action_model(len(_id_to_activity)).to(DEVICE).eval()
        load_action_weights(_action_model, ACTION_WEIGHTS)

    return _yolo_model, _action_model, _id_to_activity


def warmup():
    """Прогрев моделей"""
    try:
        yolo, action_model, _ = _load_models()

        # YOLO warmup
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        _ = yolo.predict(dummy, verbose=False)

        # Action model warmup (если есть)
        if action_model is not None:
            dummy_clip = torch.zeros((1, 3, CFG.num_frames, CFG.crop_size, CFG.crop_size)).to(DEVICE)
            with torch.no_grad():
                _ = action_model(dummy_clip)

        # VideoWriter test
        os.makedirs("static/videos", exist_ok=True)
        tmp_path = "static/videos/_warmup_test.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, 25.0, (320, 240))
        if writer.isOpened():
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            writer.write(frame)
            writer.release()
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        print("[✓] Models warmed up successfully")
    except Exception as e:
        print(f"[WARNING] Warmup partial success: {e}")


# -----------------------------
# 5) Основная функция инференса
# -----------------------------
@torch.no_grad()
def run_inference(video_path: str, out_path: str, progress_cb: Optional[Callable[[float], None]] = None) -> None:
    """Обработка видео с обнаружением птиц и распознаванием действий"""

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # гарантируем существование каталога для out_path (темповый в нашем пайплайне)
    out_dir = os.path.dirname(out_path) or "."
    os.makedirs(out_dir, exist_ok=True)

    print(f"[INFO] Processing video: {video_path}")
    start_time = time.time()

    # Временный файл для записи рядом с out_path (в темп-директории)
    tmp_raw = out_path + ".processing.mp4"

    try:
        if progress_cb: progress_cb(1)

        yolo, action_model, id_to_activity = _load_models()
        if progress_cb: progress_cb(3)  # модели подгружены

        # Открываем видео для получения параметров
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        print(f"[INFO] Video params: {width}x{height} @ {fps}fps, {total_frames} frames")

        # Получаем классы для птиц
        names = yolo.model.names if hasattr(yolo, "model") else yolo.names
        if isinstance(names, dict):
            bird_ids = [i for i, n in names.items() if n == "bird"]
        else:
            bird_ids = [i for i, n in enumerate(names) if n == "bird"]

        # Инициализация writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_raw, fourcc, fps, (width, height))
        if not writer.isOpened():
            raise ValueError("Failed to open video writer")

        if progress_cb: progress_cb(5)

        tracks: Dict[int, TrackState] = {}
        frame_idx = 0

        # Обработка через YOLO
        stream = yolo.track(
            source=video_path,
            stream=True,
            persist=True,
            classes=bird_ids,
            conf=CONF_THRES,
            iou=IOU_THRES,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=False,
        )

        last_report = -1
        report_every = 100  # кадров между апдейтами прогресса

        for result in stream:
            frame_bgr = result.orig_img.copy()

            # Обработка обнаружений
            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    track_id = int(box.id[0]) if box.id is not None else -1

                    cv2.rectangle(frame_bgr, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (0, 255, 0), 2)

                    if action_model is not None and track_id != -1:
                        if track_id not in tracks:
                            tracks[track_id] = TrackState(buffer=deque(maxlen=CFG.num_frames))

                        crop = crop_with_bbox(frame_bgr, (x1, y1, x2, y2), CFG.bbox_pad)
                        crop = resize_shorter(crop, CFG.resize_shorter)
                        crop = center_crop(crop, CFG.crop_size)

                        tracks[track_id].buffer.append(crop)
                        tracks[track_id].last_seen = frame_idx

                        if len(tracks[track_id].buffer) == CFG.num_frames:
                            clip_tensor = to_tensor_clip(list(tracks[track_id].buffer))
                            clip_tensor = clip_tensor.unsqueeze(0).to(DEVICE)

                            logits = action_model(clip_tensor)
                            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

                            if tracks[track_id].prob_ema is None:
                                tracks[track_id].prob_ema = probs
                            else:
                                tracks[track_id].prob_ema = (
                                    EMA_ALPHA * probs +
                                    (1 - EMA_ALPHA) * tracks[track_id].prob_ema
                                )

                            pred_id = tracks[track_id].prob_ema.argmax()
                            pred_p = tracks[track_id].prob_ema[pred_id]

                            tracks[track_id].last_pred_id = pred_id
                            tracks[track_id].last_pred_p = pred_p

                        if tracks[track_id].last_pred_id is not None:
                            action = id_to_activity.get(tracks[track_id].last_pred_id, "unknown")
                            label = f"Bird #{track_id}: {action} ({tracks[track_id].last_pred_p:.1%})"
                        else:
                            label = f"Bird #{track_id}: analyzing..."
                    else:
                        label = f"Bird (conf: {conf:.2f})"

                    cv2.putText(frame_bgr, label, (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Очистка старых треков
            if frame_idx % 30 == 0:
                tracks = {tid: s for tid, s in tracks.items() if frame_idx - s.last_seen < TRACK_FORGET}

            writer.write(frame_bgr)
            frame_idx += 1

            # Прогресс (не чаще, чем каждые report_every кадров)
            if total_frames > 0 and frame_idx - last_report >= report_every:
                percent = max(6.0, min(95.0, (frame_idx / total_frames) * 95.0))  # 6..95% пока идёт обработка
                if progress_cb:
                    progress_cb(percent)
                last_report = frame_idx

        writer.release()

        # Проверка результата
        if not os.path.exists(tmp_raw) or os.path.getsize(tmp_raw) == 0:
            raise ValueError("Output video is empty")

        if progress_cb: progress_cb(96)

        # Конвертация в H.264
        if convert_to_h264(tmp_raw, out_path):
            os.remove(tmp_raw)
            print(f"[✓] Video saved (H.264): {out_path}")
        else:
            os.replace(tmp_raw, out_path)
            print(f"[✓] Video saved (original codec): {out_path}")

        if progress_cb: progress_cb(98)

        elapsed = time.time() - start_time
        print(f"[✓] Processing completed in {elapsed:.2f} seconds")

    except Exception as e:
        if os.path.exists(tmp_raw):
            try:
                os.remove(tmp_raw)
            except Exception:
                pass
        raise e
