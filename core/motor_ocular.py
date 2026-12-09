"""
Motor de inferencia ocular en tiempo real IRIS (PIAD-528 - SENATI).

Integra:
- MediaPipe FaceLandmarker (486 rasgos geometricos oculares 3D).
- Calibracion precisa 13 puntos con filtrado de outliers, mascara de estabilidad
  y RidgeCV por eje (guardada en disco) + Ensamble Hibrido entrenado en Colab.
- Filtro KalmanEMASmoother adaptativo a sacadas en coordenadas de pixeles (1920x1080)
  con suavizado regulable en vivo (ema_alpha = 0.72 por defecto).
"""

from __future__ import annotations

import json
import os
import pickle
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from eyetrax.filters import KalmanEMASmoother, make_kalman
from eyetrax.gaze import GazeEstimator
from eyetrax.models import BaseModel
from eyetrax.utils.screen import get_screen_size
from eyetrax.utils.video import open_camera
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "modelos"
LIVE_MODEL_PATH = MODELS_DIR / "calibracion_en_vivo.pkl"
MIN_FEATURE_STD = 5e-4


def _open_camera_fast(index: int = 0) -> cv2.VideoCapture:
    """Abre la webcam con el backend estable de OpenCV (MSMF en Windows) evitando cuadros negros."""
    return open_camera(index)


class CameraEnhancer:
    """
    Calibra la camara en HD (1280x720 -> recorte central 960x720 4:3)
    y aplica correccion gamma adaptativa + CLAHE + nitidez para contrarrestar contraluz.
    """

    def __init__(self) -> None:
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._lut_cache: dict[int, np.ndarray] = {}
        self.last_luma: float = 0.0

    def configure_camera(self, cap: cv2.VideoCapture) -> None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    def _get_gamma_lut(self, gamma: float) -> np.ndarray:
        key = int(round(gamma * 100))
        if key not in self._lut_cache:
            # gamma < 1.0 aclara sombras ((i/255)^gamma > i/255)
            exp = max(gamma, 0.2)
            table = np.array([((i / 255.0) ** exp) * 255.0 for i in range(256)], dtype=np.uint8)
            self._lut_cache[key] = table
        return self._lut_cache[key]

    def process(self, frame: np.ndarray, enabled: bool = True) -> np.ndarray:
        h, w = frame.shape[:2]
        # Recorte central horizontal a proporcion exacta 4:3 (ej. 1280x720 -> 960x720)
        if w / max(h, 1) > 1.45:
            target_w = int(round(h * (4.0 / 3.0)))
            x0 = max(0, (w - target_w) // 2)
            frame = frame[:, x0 : x0 + target_w]
            h, w = frame.shape[:2]

        # Medir luminancia en la zona central donde se ubica el rostro (antes de mejorar)
        y1, y2 = int(h * 0.20), int(h * 0.80)
        x1, x2 = int(w * 0.25), int(w * 0.75)
        roi_gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        mean_luma = float(roi_gray.mean())
        self.last_luma = mean_luma

        if not enabled:
            return frame

        out = frame
        if mean_luma < 115.0:
            # Gamma suave (entre 0.72 y 0.92) para aclarar sombras faciales sin quemar el fondo
            frac = max(0.0, min(1.0, (115.0 - mean_luma) / 75.0))
            gamma = 0.92 - 0.20 * frac
            out = cv2.LUT(out, self._get_gamma_lut(gamma))

        # CLAHE exclusivamente en canal L (espacio LAB) para realzar contraste de iris y parpados
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_eq = self._clahe.apply(l_chan)
        out = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        # Unsharp mask sutil para definir bordes del iris
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.0)
        return cv2.addWeighted(out, 1.18, blur, -0.18, 0)


class PixelKalmanEMASmoother:
    """
    Filtro KalmanEMASmoother operando en pixeles reales de pantalla (sw x sh),
    con mediana de 5 cuadros, limitador de saltos anomalos y zona muerta de fijacion.
    """

    MAX_STEP_PX = 210.0

    def __init__(self, sw: int, sh: int, ema_alpha: float = 0.78) -> None:
        self.sw = max(int(sw), 1)
        self.sh = max(int(sh), 1)
        self.ema_alpha = float(np.clip(ema_alpha, 0.35, 0.94))
        self._buf_x: deque[float] = deque(maxlen=5)
        self._buf_y: deque[float] = deque(maxlen=5)
        self._build_smoother()

    def _build_smoother(self) -> None:
        # Filtro Kalman 2D en pixeles sereno y sin sobresaltos (meas_var=12.0)
        kf = make_kalman(process_var=20.0, measurement_var=12.0)
        self._smoother = KalmanEMASmoother(kf, ema_alpha=self.ema_alpha)

    def set_smoothness(self, ema_alpha: float) -> float:
        self.ema_alpha = float(np.clip(ema_alpha, 0.35, 0.94))
        self._smoother.ema_alpha = self.ema_alpha
        return self.ema_alpha

    def reset(self, x_norm: float = 0.5, y_norm: float = 0.5) -> None:
        self._buf_x.clear()
        self._buf_y.clear()
        self._build_smoother()
        px = float(np.clip(x_norm, 0.0, 1.0)) * self.sw
        py = float(np.clip(y_norm, 0.0, 1.0)) * self.sh
        self._smoother.ema_x = px
        self._smoother.ema_y = py

    def step(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        px_raw = float(np.clip(x_norm, 0.0, 1.0)) * self.sw
        py_raw = float(np.clip(y_norm, 0.0, 1.0)) * self.sh

        # Mediana de 5 cuadros: elimina picos de 1-2 frames por ruido de camara o parpadeo
        self._buf_x.append(px_raw)
        self._buf_y.append(py_raw)
        mx = float(np.median(self._buf_x))
        my = float(np.median(self._buf_y))

        prev_x = self._smoother.ema_x if self._smoother.ema_x is not None else mx
        prev_y = self._smoother.ema_y if self._smoother.ema_y is not None else my
        dx = mx - prev_x
        dy = my - prev_y
        dist_px = float(np.hypot(dx, dy))

        # Limitador de velocidad por cuadro: impide que un glitch teletransporte el cursor
        if dist_px > self.MAX_STEP_PX:
            scale = self.MAX_STEP_PX / dist_px
            mx = prev_x + dx * scale
            my = prev_y + dy * scale
            dist_px = self.MAX_STEP_PX

        # Zona muerta de fijacion (<= 16 px: casi inmovil) y deslizamiento controlado (>= 90 px)
        calm_alpha = min(0.94, self.ema_alpha + 0.15)
        glide_alpha = max(0.60, self.ema_alpha - 0.15)
        if dist_px <= 16.0:
            eff_alpha = calm_alpha
        elif dist_px >= 90.0:
            eff_alpha = glide_alpha
        else:
            t = (dist_px - 16.0) / (90.0 - 16.0)
            eff_alpha = calm_alpha + t * (glide_alpha - calm_alpha)

        self._smoother.ema_alpha = eff_alpha
        sx, sy = self._smoother.step(int(round(mx)), int(round(my)))
        return float(np.clip(sx / self.sw, 0.0, 1.0)), float(np.clip(sy / self.sh, 0.0, 1.0))


class ColabHybridPredictor:
    """Ejecuta el Ensamble Hibrido exacto exportado de Google Colab (Ridge + Keras Sequential)."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        ridge_path = models_dir / "modelo_ridge_pesos.json"
        tfjs_path = models_dir / "tfjs_mirada_weights.json"
        metrics_path = models_dir / "metricas_entrenamiento.json"

        if not ridge_path.exists() or not tfjs_path.exists():
            raise FileNotFoundError(
                f"No se encontraron los pesos exportados de Colab en {models_dir}. "
                "Descomprime modelos_oculares_colab.zip en la raiz del proyecto."
            )

        ridge_data = json.loads(ridge_path.read_text(encoding="utf-8"))
        tfjs_data = json.loads(tfjs_path.read_text(encoding="utf-8"))

        self.mean = np.asarray(ridge_data["mean"], dtype=np.float32)
        self.scale = np.asarray(ridge_data["scale"], dtype=np.float32)
        self.degenerate_mask = self.scale < MIN_FEATURE_STD
        self.safe_scale = np.where(self.degenerate_mask, 1.0, self.scale).astype(np.float32)

        self.ridge_coef = np.asarray(ridge_data["coef"], dtype=np.float32)
        self.ridge_intercept = np.asarray(ridge_data["intercept"], dtype=np.float32)
        self.w_ridge = float(ridge_data.get("ensemble_ridge_weight", 0.35))

        self.nn_layers: list[dict[str, Any]] = []
        for layer in tfjs_data["layers"]:
            self.nn_layers.append(
                {
                    "class_name": layer["class_name"],
                    "activation": layer.get("activation"),
                    "weights": [np.asarray(w, dtype=np.float32) for w in layer["weights"]],
                }
            )

        self.metrics: dict[str, Any] = {}
        if metrics_path.exists():
            self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        self.label = f"Ensamble Híbrido Colab (Ridge {self.w_ridge:.0%} + Sequential {1 - self.w_ridge:.0%})"

    def predict(self, features_486: np.ndarray) -> tuple[float, float]:
        x_s = (features_486.astype(np.float32) - self.mean) / self.safe_scale
        x_s[self.degenerate_mask] = 0.0
        x_s = np.clip(x_s, -8.0, 8.0)

        pred_ridge = np.clip(x_s @ self.ridge_coef.T + self.ridge_intercept, 0.0, 1.0)

        h = x_s
        for layer in self.nn_layers:
            cname = layer["class_name"]
            w = layer["weights"]
            if cname == "Dense":
                h = h @ w[0] + w[1]
                act = layer["activation"]
                if act == "relu":
                    h = np.maximum(0.0, h)
                elif act == "sigmoid":
                    h = 1.0 / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))
            elif cname == "BatchNormalization":
                gamma, beta, moving_mean, moving_var = w[0], w[1], w[2], w[3]
                h = gamma * (h - moving_mean) / np.sqrt(moving_var + 1e-3) + beta

        pred_nn = np.clip(h, 0.0, 1.0)
        blended = self.w_ridge * pred_ridge + (1.0 - self.w_ridge) * pred_nn
        return float(np.clip(blended[0], 0.0, 1.0)), float(np.clip(blended[1], 0.0, 1.0))


class LiveCalibrationPredictor:
    """
    Modelo de calibracion precisa en vivo IRIS:
    - Filtrado de outliers por punto (80% mas estable por objetivo).
    - Estandarizacion con mascara de estabilidad para anclas geometricas sin varianza.
    - Seleccion independiente de regularizacion Ridge por eje (X e Y) via GroupKFold.
    """

    def __init__(
        self,
        sw: int,
        sh: int,
        *,
        mean: np.ndarray | None = None,
        safe_scale: np.ndarray | None = None,
        degen: np.ndarray | None = None,
        mx: Ridge | None = None,
        my: Ridge | None = None,
        alpha_x: float = 4.0,
        alpha_y: float = 4.0,
        span_x: tuple[float, float] = (1.0, 0.0),
        span_y: tuple[float, float] = (1.0, 0.0),
        legacy_model: BaseModel | None = None,
        n_samples: int = 0,
        r2_cv: float = 0.0,
        row_counts: dict[str, int] | None = None,
    ) -> None:
        self.sw = max(int(sw), 1)
        self.sh = max(int(sh), 1)
        self.mean = mean
        self.safe_scale = safe_scale
        self.degen = degen
        self.mx = mx
        self.my = my
        self.alpha_x = float(alpha_x)
        self.alpha_y = float(alpha_y)
        self.span_x = (float(span_x[0]), float(span_x[1]))
        self.span_y = (float(span_y[0]), float(span_y[1]))
        self.legacy_model = legacy_model
        self.n_samples = n_samples
        self.r2_cv = r2_cv
        self.row_counts = row_counts or {}
        if r2_cv > 0:
            self.label = f"IRIS · Calibración Precisa ({n_samples} m · R² {r2_cv:.3f})"
        else:
            self.label = "IRIS · Calibración en Vivo (Guardada)"

    @staticmethod
    def _trim_point_outliers(
        X: np.ndarray, y_norm: np.ndarray, keep_pct: float = 80.0
    ) -> tuple[np.ndarray, np.ndarray]:
        pts = np.round(y_norm, 4)
        unique_pts = np.unique(pts, axis=0)
        keep_indices: list[np.ndarray] = []
        for pt in unique_pts:
            idx = np.where((pts == pt).all(axis=1))[0]
            if len(idx) >= 6:
                med = np.median(X[idx], axis=0)
                dist = np.linalg.norm(X[idx] - med, axis=1)
                thr = float(np.percentile(dist, keep_pct))
                keep_indices.append(idx[dist <= thr])
            else:
                keep_indices.append(idx)
        sel = np.sort(np.concatenate(keep_indices))
        return X[sel], y_norm[sel]

    def _transform_single(self, features_486: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.safe_scale is not None and self.degen is not None
        x_s = (features_486.astype(np.float32) - self.mean) / self.safe_scale
        x_s[self.degen] = 0.0
        return np.clip(x_s, -8.0, 8.0)

    @classmethod
    def fit_from_samples(cls, X: np.ndarray, y_norm: np.ndarray, sw: int, sh: int) -> "LiveCalibrationPredictor":
        X_clean, y_clean = cls._trim_point_outliers(X, y_norm, keep_pct=75.0)

        scaler = StandardScaler().fit(X_clean)
        mean = scaler.mean_.astype(np.float32)
        scale = scaler.scale_.astype(np.float32)
        degen = scale < MIN_FEATURE_STD
        safe_scale = np.where(degen, 1.0, scale).astype(np.float32)

        X_s = ((X_clean.astype(np.float32) - mean) / safe_scale)
        X_s[:, degen] = 0.0
        X_s = np.clip(X_s, -8.0, 8.0)

        # Seleccion independiente de alpha para X e Y (penalizacion moderada para no encoger bordes)
        groups = np.array([f"{pt[0]:.3f}_{pt[1]:.3f}" for pt in y_clean])
        n_groups = len(np.unique(groups))
        best_ax, best_ay = 4.0, 4.0
        if n_groups >= 4 and len(X_s) >= 25:
            gkf = GroupKFold(n_splits=min(5, n_groups))
            alphas = [1.5, 4.0, 10.0]
            best_ex, best_ey = float("inf"), float("inf")
            for a in alphas:
                ex_list, ey_list = [], []
                for tr, va in gkf.split(X_s, y_clean, groups):
                    px_va = Ridge(alpha=a).fit(X_s[tr], y_clean[tr, 0]).predict(X_s[va])
                    py_va = Ridge(alpha=a).fit(X_s[tr], y_clean[tr, 1]).predict(X_s[va])
                    ex_list.append(float(np.mean((px_va - y_clean[va, 0]) ** 2)))
                    ey_list.append(float(np.mean((py_va - y_clean[va, 1]) ** 2)))
                if float(np.mean(ex_list)) < best_ex:
                    best_ex, best_ax = float(np.mean(ex_list)), a
                if float(np.mean(ey_list)) < best_ey:
                    best_ey, best_ay = float(np.mean(ey_list)), a

        mx = Ridge(alpha=best_ax).fit(X_s, y_clean[:, 0])
        my = Ridge(alpha=best_ay).fit(X_s, y_clean[:, 1])

        # Compensacion afin del rango para eliminar el encogimiento de Ridge y llegar a los 4 extremos
        def _fit_span(pred_tr: np.ndarray, target: np.ndarray) -> tuple[float, float]:
            if float(np.std(pred_tr)) < 1e-4:
                return (1.0, 0.0)
            slope, bias = np.polyfit(pred_tr, target, 1)
            slope = float(np.clip(slope, 1.0, 1.35))
            bias = float(np.mean(target) - slope * np.mean(pred_tr))
            return (slope, bias)

        span_x = _fit_span(mx.predict(X_s), y_clean[:, 0])
        span_y = _fit_span(my.predict(X_s), y_clean[:, 1])

        row_counts = {
            "top": int(np.sum(y_clean[:, 1] < 0.36)),
            "mid": int(np.sum((y_clean[:, 1] >= 0.36) & (y_clean[:, 1] <= 0.64))),
            "bottom": int(np.sum(y_clean[:, 1] > 0.64)),
        }
        r2_cv = 0.0
        if len(X_s) >= 25:
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            rx = float(cross_val_score(Ridge(alpha=best_ax), X_s, y_clean[:, 0], cv=kf, scoring="r2").mean())
            ry = float(cross_val_score(Ridge(alpha=best_ay), X_s, y_clean[:, 1], cv=kf, scoring="r2").mean())
            r2_cv = 0.5 * (rx + ry)

        return cls(
            sw=sw,
            sh=sh,
            mean=mean,
            safe_scale=safe_scale,
            degen=degen,
            mx=mx,
            my=my,
            alpha_x=best_ax,
            alpha_y=best_ay,
            span_x=span_x,
            span_y=span_y,
            n_samples=len(X_clean),
            r2_cv=r2_cv,
            row_counts=row_counts,
        )

    def save(self, path: Path = LIVE_MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.legacy_model is not None and self.mx is None:
            self.legacy_model.save(path)
            return
        payload = {
            "format": "iris_live_v2",
            "mean": self.mean,
            "safe_scale": self.safe_scale,
            "degen": self.degen,
            "mx": self.mx,
            "my": self.my,
            "alpha_x": self.alpha_x,
            "alpha_y": self.alpha_y,
            "span_x": self.span_x,
            "span_y": self.span_y,
            "n_samples": self.n_samples,
            "r2_cv": self.r2_cv,
            "row_counts": self.row_counts,
        }
        with path.open("wb") as fh:
            pickle.dump(payload, fh)

    @classmethod
    def load(cls, path: Path, sw: int, sh: int) -> "LiveCalibrationPredictor":
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if isinstance(obj, dict) and obj.get("format") == "iris_live_v2":
            return cls(
                sw=sw,
                sh=sh,
                mean=np.asarray(obj["mean"], dtype=np.float32),
                safe_scale=np.asarray(obj["safe_scale"], dtype=np.float32),
                degen=np.asarray(obj["degen"], dtype=bool),
                mx=obj["mx"],
                my=obj["my"],
                alpha_x=float(obj.get("alpha_x", 4.0)),
                alpha_y=float(obj.get("alpha_y", 4.0)),
                span_x=tuple(obj.get("span_x", (1.0, 0.0))),
                span_y=tuple(obj.get("span_y", (1.0, 0.0))),
                n_samples=int(obj.get("n_samples", 0)),
                r2_cv=float(obj.get("r2_cv", 0.0)),
                row_counts=obj.get("row_counts") or {},
            )
        # Respaldo transparente si existe una calibracion anterior en disco
        legacy = BaseModel.load(path)
        return cls(sw=sw, sh=sh, legacy_model=legacy)

    def predict(self, features_486: np.ndarray) -> tuple[float, float]:
        if self.mx is not None and self.my is not None:
            x_s = self._transform_single(features_486).reshape(1, -1)
            px = float(self.mx.predict(x_s)[0]) * self.span_x[0] + self.span_x[1]
            py = float(self.my.predict(x_s)[0]) * self.span_y[0] + self.span_y[1]
            return float(np.clip(px, 0.0, 1.0)), float(np.clip(py, 0.0, 1.0))

        assert self.legacy_model is not None
        pred_px = self.legacy_model.predict(np.asarray([features_486], dtype=np.float32))[0]
        return (
            float(np.clip(pred_px[0] / self.sw, 0.0, 1.0)),
            float(np.clip(pred_px[1] / self.sh, 0.0, 1.0)),
        )


@dataclass
class GazeState:
    x: float = 0.5
    y: float = 0.5
    raw_x: float = 0.5
    raw_y: float = 0.5
    face_detected: bool = False
    blink: bool = False
    long_blink: bool = False
    close_progress: float = 0.0
    double_blink_seq: int = 0
    fps: float = 0.0
    infer_ms: float = 0.0
    smoothness: float = 0.78
    camera_enhance: bool = True
    cam_res: str = ""
    face_luma: float = 0.0
    camera_index: int = 0
    has_saved_calibration: bool = False
    model_mode: str = "colab"
    model_label: str = ""
    camera_ok: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "raw_x": round(self.raw_x, 4),
            "raw_y": round(self.raw_y, 4),
            "face_detected": self.face_detected,
            "blink": self.blink,
            "long_blink": self.long_blink,
            "close_progress": round(self.close_progress, 3),
            "double_blink_seq": self.double_blink_seq,
            "fps": round(self.fps, 1),
            "infer_ms": round(self.infer_ms, 2),
            "smoothness": round(self.smoothness, 2),
            "camera_enhance": self.camera_enhance,
            "cam_res": self.cam_res,
            "face_luma": round(self.face_luma, 1),
            "camera_index": self.camera_index,
            "has_saved_calibration": self.has_saved_calibration,
            "model_mode": self.model_mode,
            "model_label": self.model_label,
            "camera_ok": self.camera_ok,
            "ts": round(self.timestamp, 3),
        }


class DoubleBlinkTracker:
    """
    Detector robusto de parpadeo intencional y doble parpadeo con linea base de ojo abierto
    (percentil 85 de EAR) e histeresis multi-cuadro para eliminar falsas activaciones.
    """

    def __init__(self) -> None:
        self._open_ear_buf: deque[float] = deque(maxlen=120)
        self._closed_frames: int = 0
        self._open_frames: int = 0
        self._in_closed_state: bool = False
        self._closed_started_at: float | None = None
        self._blink_freeze_until: float = 0.0
        self._recent_blinks: deque[float] = deque(maxlen=4)
        self._last_double_blink_at: float = 0.0
        self.double_blink_seq: int = 0

    def reset_state(self) -> None:
        self._closed_frames = 0
        self._open_frames = 0
        self._in_closed_state = False
        self._closed_started_at = None

    def update(
        self, ear: float | None, now: float, face_ok: bool, cal_on: bool = False
    ) -> tuple[bool, bool, bool, float]:
        """Retorna (cursor_freeze, long_blink_click, double_blink_triggered, close_progress)."""
        if not face_ok or ear is None or ear <= 0.0:
            self.reset_state()
            return False, False, False, 0.0

        if len(self._open_ear_buf) < 15:
            self._open_ear_buf.append(ear)
            return False, False, False, 0.0

        open_ref = float(np.percentile(self._open_ear_buf, 85))
        if open_ref <= 1e-6:
            return False, False, False, 0.0

        # Solo alimenta la linea base cuando el ojo esta claramente abierto
        if ear >= 0.58 * open_ref:
            self._open_ear_buf.append(ear)

        # Congela el cursor mientras entrecierra o parpadea (< 62% del ojo abierto) + 160 ms
        if ear < 0.62 * open_ref:
            self._blink_freeze_until = now + 0.16
        cursor_freeze = bool(ear < 0.62 * open_ref or now < self._blink_freeze_until)

        # Maquina de estados:
        # - Parpadeo corto (0.08-0.36 s) x2 seguidos -> PAUSA / REANUDAR
        # - Cierre firme sostenido (>= 0.42 s)       -> CLIC en tarjeta enfocada (nunca se cruza con pausa)
        double_triggered = False
        long_blink = False
        close_progress = 0.0

        if not self._in_closed_state:
            if ear < 0.56 * open_ref:
                self._closed_frames += 1
                if self._closed_frames >= 2:
                    self._in_closed_state = True
                    self._closed_started_at = now - 0.04
                    self._open_frames = 0
            else:
                self._closed_frames = 0
        else:
            closed_dur = max(0.0, now - self._closed_started_at) if self._closed_started_at is not None else 0.0
            close_progress = float(min(1.0, closed_dur / 0.42))
            if closed_dur >= 0.42:
                long_blink = True

            if ear > 0.68 * open_ref:
                self._open_frames += 1
                if self._open_frames >= 1:
                    dur = closed_dur
                    self._in_closed_state = False
                    self._closed_frames = 0
                    self._open_frames = 0
                    self._closed_started_at = None
                    close_progress = 0.0
                    # Solo parpadeos cortos (< 0.36 s) cuentan para doble parpadeo de pausa
                    if 0.08 <= dur <= 0.36 and not cal_on:
                        self._recent_blinks.append(now)
                        if len(self._recent_blinks) >= 2:
                            gap = self._recent_blinks[-1] - self._recent_blinks[-2]
                            if 0.14 <= gap <= 1.05 and (now - self._last_double_blink_at) >= 1.60:
                                self.double_blink_seq += 1
                                self._last_double_blink_at = now
                                self._recent_blinks.clear()
                                double_triggered = True
                    elif dur >= 0.42:
                        # Un cierre firme de clic limpia la cola de doble parpadeo
                        self._recent_blinks.clear()
            else:
                self._open_frames = 0

        return cursor_freeze, long_blink, double_triggered, close_progress


class OcularEngine:
    """Gestiona camara, MediaPipe, modelo activo (Calibracion en Vivo o Colab) y KalmanEMASmoother."""

    def __init__(self, camera_index: int = 0, models_dir: Path = MODELS_DIR):
        self.camera_index = camera_index
        self.sw, self.sh = get_screen_size()
        self.colab_model = ColabHybridPredictor(models_dir=models_dir)
        self.smoother = PixelKalmanEMASmoother(self.sw, self.sh, ema_alpha=0.78)
        self._enhancer = CameraEnhancer()
        self._camera_enhance = True

        # Si existe una calibracion en vivo guardada recientemente, la carga al iniciar
        has_saved = LIVE_MODEL_PATH.exists()
        if has_saved:
            try:
                self.active_model: ColabHybridPredictor | LiveCalibrationPredictor = LiveCalibrationPredictor.load(
                    LIVE_MODEL_PATH, self.sw, self.sh
                )
                self.model_mode = "live"
            except Exception:
                self.active_model = self.colab_model
                self.model_mode = "colab"
        else:
            self.active_model = self.colab_model
            self.model_mode = "colab"

        self._lock = threading.Lock()
        self._state = GazeState(
            smoothness=self.smoother.ema_alpha,
            camera_index=camera_index,
            has_saved_calibration=has_saved,
            model_mode=self.model_mode,
            model_label=self.active_model.label,
        )
        self._latest_jpeg: bytes | None = None
        self._blink_tracker = DoubleBlinkTracker()
        self._user_paused: bool = False

        # Cambio de camara sincronizado con el hilo de captura
        self._cam_switch_req: int | None = None
        self._cam_switch_done = threading.Event()
        self._cam_switch_result: dict[str, Any] = {}

        # Buffer para calibracion guiada de 9 puntos en vivo
        self._cal_active = False
        self._cal_target: tuple[float, float] | None = None
        self._cal_X: list[np.ndarray] = []
        self._cal_y: list[list[float]] = []

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="OcularEngineLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def get_preview_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def get_colab_metrics(self) -> dict[str, Any]:
        return self.colab_model.metrics

    def set_smoothness(self, ema_alpha: float) -> float:
        with self._lock:
            val = self.smoother.set_smoothness(ema_alpha)
            self._state.smoothness = val
            return val

    def set_camera_enhance(self, enabled: bool) -> bool:
        with self._lock:
            self._camera_enhance = bool(enabled)
            self._state.camera_enhance = self._camera_enhance
            return self._camera_enhance

    def set_paused(self, paused: bool) -> bool:
        with self._lock:
            was_paused = self._user_paused
            self._user_paused = bool(paused)
            if was_paused and not self._user_paused:
                # Reinicia la inercia de Kalman en la posicion actual para que al volver no se desvie
                self.smoother.reset(self._state.x, self._state.y)
                self._blink_tracker._recent_blinks.clear()
            return self._user_paused

    def switch_camera(self, new_index: int) -> dict[str, Any]:
        idx = int(new_index)
        if idx < 0 or idx > 5:
            return {
                "ok": False,
                "error": f"Índice de cámara fuera de rango ({idx})",
                "camera_index": self.camera_index,
            }
        with self._lock:
            if idx == self.camera_index and self._state.camera_ok:
                return {"ok": True, "camera_index": idx}
            self._cam_switch_done.clear()
            self._cam_switch_result = {}
            self._cam_switch_req = idx

        if not self._cam_switch_done.wait(timeout=7.5):
            return {
                "ok": False,
                "error": f"No se recibió respuesta de la cámara {idx}",
                "camera_index": self.camera_index,
            }
        with self._lock:
            return dict(self._cam_switch_result)

    # --- API de Calibracion guiada 13 puntos IRIS ---
    def start_calibration(self) -> None:
        with self._lock:
            self._cal_X.clear()
            self._cal_y.clear()
            self._cal_target = None
            self._cal_active = True

    def set_calibration_point(self, x_norm: float | None, y_norm: float | None) -> int:
        with self._lock:
            if x_norm is None or y_norm is None:
                self._cal_target = None
            else:
                self._cal_target = (float(x_norm), float(y_norm))
            return len(self._cal_X)

    def finish_calibration(self) -> dict[str, Any]:
        with self._lock:
            self._cal_active = False
            self._cal_target = None
            X_list = list(self._cal_X)
            y_list = list(self._cal_y)

        if len(X_list) < 25:
            return {
                "ok": False,
                "error": f"Se capturaron muy pocas muestras ({len(X_list)}). Verifica iluminación frontal y reintenta.",
            }

        X_arr = np.asarray(X_list, dtype=np.float32)
        y_arr = np.asarray(y_list, dtype=np.float32)
        live_model = LiveCalibrationPredictor.fit_from_samples(X_arr, y_arr, self.sw, self.sh)
        live_model.save(LIVE_MODEL_PATH)

        with self._lock:
            self.active_model = live_model
            self.model_mode = "live"
            self.smoother.reset(0.5, 0.5)
            self._state.model_mode = "live"
            self._state.model_label = live_model.label
            self._state.has_saved_calibration = True

        return {
            "ok": True,
            "samples": live_model.n_samples,
            "row_counts": live_model.row_counts,
            "r2_cv": round(live_model.r2_cv, 4),
            "model_label": live_model.label,
        }

    def cancel_calibration(self) -> None:
        with self._lock:
            self._cal_active = False
            self._cal_target = None

    def restore_colab_model(self) -> dict[str, Any]:
        with self._lock:
            self.active_model = self.colab_model
            self.model_mode = "colab"
            self.smoother.reset(0.5, 0.5)
            self._state.model_mode = "colab"
            self._state.model_label = self.colab_model.label
            self._state.has_saved_calibration = LIVE_MODEL_PATH.exists()
        return {"ok": True, "model_label": self.colab_model.label}

    def clear_saved_calibration(self) -> dict[str, Any]:
        LIVE_MODEL_PATH.unlink(missing_ok=True)
        with self._lock:
            self.active_model = self.colab_model
            self.model_mode = "colab"
            self.smoother.reset(0.5, 0.5)
            self._state.model_mode = "colab"
            self._state.model_label = self.colab_model.label
            self._state.has_saved_calibration = False
        return {
            "ok": True,
            "model_label": self.colab_model.label,
            "has_saved_calibration": False,
        }

    def _loop(self) -> None:
        estimator: GazeEstimator | None = None
        cap: cv2.VideoCapture | None = None
        fps_ema = 0.0
        prev_t = time.perf_counter()
        frame_counter = 0

        try:
            # Umbral 0.58 para que mirar abajo no dispare falsos parpadeos
            estimator = GazeEstimator(model_name="ridge", blink_threshold_ratio=0.58)
            cap = _open_camera_fast(self.camera_index)
            self._enhancer.configure_camera(cap)
            with self._lock:
                self._state.camera_ok = True

            while not self._stop_event.is_set():
                with self._lock:
                    req_idx = self._cam_switch_req
                    self._cam_switch_req = None
                if req_idx is not None:
                    new_cap: cv2.VideoCapture | None = None
                    try:
                        new_cap = _open_camera_fast(req_idx)
                        ok_t, frm_t = (
                            new_cap.read() if new_cap is not None and new_cap.isOpened() else (False, None)
                        )
                        if ok_t and frm_t is not None:
                            if cap is not None:
                                cap.release()
                            cap = new_cap
                            new_cap = None
                            self._enhancer.configure_camera(cap)
                            with self._lock:
                                self.camera_index = req_idx
                                self._state.camera_index = req_idx
                                self._state.camera_ok = True
                            switch_res = {"ok": True, "camera_index": req_idx}
                        else:
                            if new_cap is not None:
                                new_cap.release()
                            switch_res = {
                                "ok": False,
                                "error": f"No se detectó cámara en índice {req_idx}",
                                "camera_index": self.camera_index,
                            }
                    except Exception:
                        if new_cap is not None:
                            new_cap.release()
                        switch_res = {
                            "ok": False,
                            "error": f"No se detectó cámara en índice {req_idx}",
                            "camera_index": self.camera_index,
                        }
                    with self._lock:
                        self._cam_switch_result = switch_res
                    self._cam_switch_done.set()

                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                with self._lock:
                    enhance_on = self._camera_enhance
                frame_proc = self._enhancer.process(frame, enabled=enhance_on)
                cam_res = f"{frame_proc.shape[1]}x{frame_proc.shape[0]}"
                face_luma = self._enhancer.last_luma

                now = time.perf_counter()
                dt = max(now - prev_t, 1e-4)
                prev_t = now
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                t_inf0 = time.perf_counter()
                features, _blink_raw = estimator.extract_features(frame_proc)
                face_ok = features is not None
                ear_val = (
                    float(estimator._ear_history[-1])
                    if (face_ok and getattr(estimator, "_ear_history", None))
                    else None
                )

                with self._lock:
                    model_ref = self.active_model
                    cal_on = self._cal_active
                    cal_pt = self._cal_target
                    user_paused = self._user_paused

                eyes_paused, long_blink, _dbl, close_progress = self._blink_tracker.update(
                    ear_val, now, face_ok, cal_on=cal_on
                )

                # Solo captura muestras de calibracion cuando los ojos estan realmente abiertos
                if face_ok and cal_on and cal_pt is not None and not eyes_paused:
                    with self._lock:
                        self._cal_X.append(features.copy())
                        self._cal_y.append([cal_pt[0], cal_pt[1]])

                raw_x, raw_y = self._state.raw_x, self._state.raw_y
                smooth_x, smooth_y = self._state.x, self._state.y
                infer_ms = 0.0

                # En pausa congela el filtro de Kalman (no acumula inercia ni tirones de parpadeo)
                if face_ok and not eyes_paused and not user_paused:
                    raw_x, raw_y = model_ref.predict(features)
                    # Expansion suave desde el centro para alcanzar sin esfuerzo los 4 extremos
                    raw_x = float(np.clip(0.5 + (raw_x - 0.5) * 1.15, 0.0, 1.0))
                    raw_y = float(np.clip(0.5 + (raw_y - 0.5) * 1.18, 0.0, 1.0))
                    infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                    with self._lock:
                        smooth_x, smooth_y = self.smoother.step(raw_x, raw_y)

                # Vista previa natural 16:9 (sin manchas CLAHE ni estiramiento) cada 2 frames
                frame_counter += 1
                jpeg_bytes = None
                if frame_counter % 2 == 0:
                    fh, fw = frame.shape[:2]
                    prev_w = 640
                    prev_h = max(180, int(round(prev_w * fh / max(fw, 1))))
                    thumb = cv2.resize(cv2.flip(frame, 1), (prev_w, prev_h), interpolation=cv2.INTER_AREA)
                    if face_luma < 65.0:
                        thumb = cv2.LUT(thumb, self._enhancer._get_gamma_lut(0.86))
                    border_col = (129, 185, 16) if (face_ok and not eyes_paused) else ((70, 180, 245) if face_ok else (113, 113, 244))
                    cv2.rectangle(thumb, (0, 0), (prev_w - 1, prev_h - 1), border_col, 3)
                    ok_enc, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                    if ok_enc:
                        jpeg_bytes = buf.tobytes()

                with self._lock:
                    self._state.x = smooth_x
                    self._state.y = smooth_y
                    self._state.raw_x = raw_x
                    self._state.raw_y = raw_y
                    self._state.face_detected = face_ok
                    self._state.blink = eyes_paused
                    self._state.long_blink = long_blink
                    self._state.close_progress = close_progress
                    self._state.double_blink_seq = self._blink_tracker.double_blink_seq
                    self._state.fps = fps_ema
                    self._state.infer_ms = infer_ms
                    self._state.camera_enhance = enhance_on
                    self._state.cam_res = cam_res
                    self._state.face_luma = face_luma
                    self._state.camera_index = self.camera_index
                    self._state.model_mode = self.model_mode
                    self._state.model_label = model_ref.label
                    self._state.timestamp = time.time()
                    if jpeg_bytes is not None:
                        self._latest_jpeg = jpeg_bytes

        except Exception as exc:
            with self._lock:
                self._state.camera_ok = False
                self._state.model_label = f"Error cámara: {exc}"
        finally:
            if cap is not None:
                cap.release()
            if estimator is not None:
                estimator.close()
