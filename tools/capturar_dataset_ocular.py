"""
Capturador guiado de Dataset Ocular compatible con IRIS / PIAD-528 (486 rasgos).
Curso: PIAD-528 - Taller de Desarrollo de Aplicaciones con Machine Learning (SENATI)

Uso:
    python tools/capturar_dataset_ocular.py
    python tools/capturar_dataset_ocular.py --usuario luis --modo 25p
    python tools/capturar_dataset_ocular.py --modo 9p --reiniciar
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from eyetrax.calibration.common import compute_grid_points_from_shape
from eyetrax.gaze import GazeEstimator
from eyetrax.utils.screen import get_screen_size
from eyetrax.utils.video import open_camera
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "dataset_ocular.csv"
WINDOW_NAME = "Calibracion Ocular - PIAD-528"

# Colores BGR (alto contraste, fondo oscuro para relajar la pupila)
BG_COLOR = (18, 20, 26)
TEXT_PRIMARY = (240, 244, 248)
TEXT_MUTED = (165, 175, 190)
ACCENT_GREEN = (90, 230, 140)
ACCENT_CYAN = (245, 210, 70)
ACCENT_RED = (80, 90, 245)
ACCENT_YELLOW = (70, 220, 250)


def draw_centered_text(
    canvas: np.ndarray,
    text: str,
    y: int,
    scale: float = 1.0,
    color: tuple[int, int, int] = TEXT_PRIMARY,
    thickness: int = 2,
) -> None:
    sw = canvas.shape[1]
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(20, (sw - tw) // 2)
    cv2.putText(
        canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def wait_for_face_ready(
    cap: cv2.VideoCapture,
    estimator: GazeEstimator,
    sw: int,
    sh: int,
    total_points: int,
    countdown_sec: float = 2.5,
) -> bool:
    """
    Muestra vista previa de la camara para centrar el rostro e inicia cuenta regresiva
    cuando el rostro esta estable y sin parpadear.
    """
    cv2.namedWindow(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    stable_since: float | None = None
    ready_started = False

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        features, blink = estimator.extract_features(frame)
        face_ok = features is not None and not blink

        canvas = np.full((sh, sw, 3), BG_COLOR, dtype=np.uint8)

        draw_centered_text(
            canvas,
            "CAPTURA DE DATASET OCULAR - SENATI PIAD-528",
            int(sh * 0.12),
            scale=1.1,
            color=ACCENT_CYAN,
            thickness=2,
        )
        draw_centered_text(
            canvas,
            f"Se mostraran {total_points} puntos verdes. Sigue cada punto SOLO con la mirada.",
            int(sh * 0.19),
            scale=0.8,
            color=TEXT_PRIMARY,
            thickness=2,
        )
        draw_centered_text(
            canvas,
            "Manten la cabeza quieta, buena luz frontal y evita reflejos. (ESC para cancelar)",
            int(sh * 0.24),
            scale=0.68,
            color=TEXT_MUTED,
            thickness=1,
        )

        # Miniatura de camara espejada en el centro
        preview_w = min(420, sw // 3)
        preview_h = int(preview_w * frame.shape[0] / max(frame.shape[1], 1))
        preview = cv2.resize(cv2.flip(frame, 1), (preview_w, preview_h))
        px = (sw - preview_w) // 2
        py = (sh - preview_h) // 2 + 10
        border_color = ACCENT_GREEN if face_ok else ACCENT_RED
        cv2.rectangle(
            canvas,
            (px - 4, py - 4),
            (px + preview_w + 4, py + preview_h + 4),
            border_color,
            3,
        )
        canvas[py : py + preview_h, px : px + preview_w] = preview

        now = time.time()
        if face_ok:
            if not ready_started:
                stable_since = now
                ready_started = True
            elapsed = now - (stable_since or now)
            remaining = max(0.0, countdown_sec - elapsed)
            draw_centered_text(
                canvas,
                f"Rostro detectado correctamente. Iniciando en {remaining:.1f} s...",
                py + preview_h + 55,
                scale=0.85,
                color=ACCENT_GREEN,
                thickness=2,
            )
            # Barra de carga
            bar_w = preview_w
            bar_x = px
            bar_y = py + preview_h + 80
            fill_w = int(bar_w * min(1.0, elapsed / countdown_sec))
            cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + 14), (55, 62, 78), -1)
            cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + 14), ACCENT_GREEN, -1)
            if elapsed >= countdown_sec:
                return True
        else:
            ready_started = False
            stable_since = None
            status_msg = (
                "Ojos cerrados / parpadeo..." if features is not None else "No se detecta rostro - centrate frente a la camara"
            )
            draw_centered_text(
                canvas,
                status_msg,
                py + preview_h + 55,
                scale=0.82,
                color=ACCENT_RED,
                thickness=2,
            )

        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            return False


def capture_grid_points(
    cap: cv2.VideoCapture,
    estimator: GazeEstimator,
    points: list[tuple[int, int]],
    sw: int,
    sh: int,
    pulse_sec: float = 0.85,
    settle_sec: float = 0.15,
    capture_sec: float = 1.0,
) -> list[dict] | None:
    """
    Recorre cada punto de la cuadricula:
    1) Pulso visual (el usuario mueve la mirada hacia el objetivo)
    2) Captura estable (descarta los primeros `settle_sec` segundos de reaccion sacadica)
    """
    rows: list[dict] = []
    total_pts = len(points)

    for idx, (tx, ty) in enumerate(points):
        # Fase 1: Pulso para atraer la mirada
        t0 = time.time()
        final_radius = 18
        while True:
            elapsed = time.time() - t0
            if elapsed >= pulse_sec:
                break
            ok, frame = cap.read()
            if not ok:
                continue
            # Mantiene el tracker de MediaPipe actualizado sin guardar aun
            estimator.extract_features(frame)

            canvas = np.full((sh, sw, 3), BG_COLOR, dtype=np.uint8)
            progress = f"Punto {idx + 1}/{total_pts}  |  Muestras validas: {len(rows)}  |  ESC: salir"
            cv2.putText(
                canvas, progress, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_MUTED, 1, cv2.LINE_AA
            )

            radius = 14 + int(12 * abs(np.sin(2.0 * np.pi * elapsed)))
            final_radius = radius
            cv2.circle(canvas, (tx, ty), radius, ACCENT_GREEN, -1, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty), 4, (20, 20, 20), -1, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, canvas)
            if (cv2.waitKey(1) & 0xFF) == 27:
                return None

        # Fase 2: Captura con anillo de progreso
        t1 = time.time()
        point_samples = 0
        while True:
            elapsed = time.time() - t1
            if elapsed >= capture_sec:
                break
            ok, frame = cap.read()
            if not ok:
                continue

            features, blink = estimator.extract_features(frame)
            face_ok = features is not None and not blink

            if face_ok and elapsed >= settle_sec:
                row = {
                    "point_id": idx,
                    "screen_w": sw,
                    "screen_h": sh,
                    "target_x": tx,
                    "target_y": ty,
                    "x_norm": round(tx / float(sw), 6),
                    "y_norm": round(ty / float(sh), 6),
                }
                for f_idx, val in enumerate(features):
                    row[f"f_{f_idx:03d}"] = float(val)
                rows.append(row)
                point_samples += 1

            canvas = np.full((sh, sw, 3), BG_COLOR, dtype=np.uint8)
            progress = (
                f"Punto {idx + 1}/{total_pts} (punto actual: {point_samples} frames)  |  "
                f"Total: {len(rows)}  |  ESC: salir"
            )
            cv2.putText(
                canvas, progress, (24, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT_MUTED, 1, cv2.LINE_AA
            )

            dot_color = ACCENT_GREEN if face_ok else ACCENT_YELLOW
            cv2.circle(canvas, (tx, ty), final_radius, dot_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (tx, ty), 4, (20, 20, 20), -1, cv2.LINE_AA)

            t_ratio = min(1.0, elapsed / capture_sec)
            ease = t_ratio * t_ratio * (3.0 - 2.0 * t_ratio)
            angle = int(360 * (1.0 - ease))
            cv2.ellipse(
                canvas,
                (tx, ty),
                (38, 38),
                0,
                -90,
                -90 + angle,
                TEXT_PRIMARY,
                3,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, canvas)
            if (cv2.waitKey(1) & 0xFF) == 27:
                return None

    return rows


def quick_sanity_check(df: pd.DataFrame) -> None:
    """
    Evalua rapidamente la calidad del dataset recien capturado con Ridge 5-Fold CV
    para avisar al usuario antes de subirlo a Google Colab.
    """
    feature_cols = [c for c in df.columns if c.startswith("f_")]
    if len(df) < 40 or len(feature_cols) != 486:
        print("[AVISO] Muy pocas muestras para evaluar calidad local.")
        return

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[["x_norm", "y_norm"]].to_numpy(dtype=np.float32)

    pipe = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    r2_x = cross_val_score(pipe, X, y[:, 0], cv=kf, scoring="r2").mean()
    r2_y = cross_val_score(pipe, X, y[:, 1], cv=kf, scoring="r2").mean()
    r2_avg = 0.5 * (r2_x + r2_y)

    print("\n" + "=" * 62)
    print("  DIAGNOSTICO RAPIDO DE CALIDAD DEL DATASET (5-Fold CV)")
    print("=" * 62)
    print(f"  Muestras totales en CSV : {len(df)}")
    print(f"  Features por muestra    : {len(feature_cols)} (MediaPipe 3D estandar)")
    print(f"  Puntos unicos cubiertos : {df['point_id'].nunique()}")
    print(f"  R2 estimado eje X       : {r2_x:.4f}")
    print(f"  R2 estimado eje Y       : {r2_y:.4f}")
    print(f"  R2 promedio estimado    : {r2_avg:.4f}")
    if r2_avg >= 0.90:
        print("  Estado: EXCELENTE! Listo para subir y entrenar en Google Colab.")
    elif r2_avg >= 0.80:
        print("  Estado: BUENO. Puedes subirlo a Colab o hacer 1 pasada extra para superar 0.90.")
    else:
        print("  Estado: MEJORABLE. Revisa iluminacion frontal, no muevas la cabeza y repite con --reiniciar.")
    print("=" * 62 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capturador guiado de dataset ocular para Google Colab (IRIS / PIAD-528)"
    )
    parser.add_argument(
        "--modo",
        choices=["9p", "25p"],
        default="25p",
        help="Cuadricula de calibracion: 25p (5x5, recomendado ~45s) o 9p (3x3, rapido ~18s).",
    )
    parser.add_argument(
        "--usuario",
        default="usuario_1",
        help="Etiqueta del participante (ej. luis, kleverd, michel).",
    )
    parser.add_argument(
        "--camara",
        type=int,
        default=0,
        help="Indice de camara web (por defecto 0).",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Ruta del archivo CSV de salida.",
    )
    parser.add_argument(
        "--reiniciar",
        action="store_true",
        help="Sobrescribe el CSV anterior en lugar de agregar nuevas muestras.",
    )
    args = parser.parse_args()

    sw, sh = get_screen_size()
    grid_rows, grid_cols = (5, 5) if args.modo == "25p" else (3, 3)
    points = compute_grid_points_from_shape(
        rows=grid_rows,
        cols=grid_cols,
        sw=sw,
        sh=sh,
        margin_ratio=0.08,
        order="serpentine",
    )

    print(f"[INFO] Pantalla detectada: {sw}x{sh} | Modo: {args.modo} ({len(points)} puntos)")
    print("[INFO] Inicializando MediaPipe FaceLandmarker (486 rasgos)...")
    estimator = GazeEstimator(model_name="ridge")
    cap = open_camera(args.camara)

    try:
        if not wait_for_face_ready(cap, estimator, sw, sh, len(points)):
            print("[INFO] Captura cancelada por el usuario.")
            return 1

        rows = capture_grid_points(cap, estimator, points, sw, sh)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        estimator.close()

    if not rows:
        print("[INFO] No se guardaron datos (captura cancelada o sin rostro detectado).")
        return 1

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_df = pd.DataFrame(rows)
    new_df.insert(0, "session_id", session_id)
    new_df.insert(0, "participant", args.usuario)

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    if args.salida.exists() and not args.reiniciar:
        prev_df = pd.read_csv(args.salida)
        final_df = pd.concat([prev_df, new_df], ignore_index=True)
        print(f"[INFO] Se agregaron {len(new_df)} muestras nuevas a {args.salida}")
    else:
        final_df = new_df
        print(f"[INFO] Dataset guardado en {args.salida} ({len(final_df)} muestras)")

    final_df.to_csv(args.salida, index=False)
    quick_sanity_check(final_df)
    print(f"Siguiente paso: sube '{args.salida.name}' y 'colab/entrenamiento_rastreo_ocular.ipynb' a Google Colab.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
