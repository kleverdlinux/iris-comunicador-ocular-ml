r"""
Servidor principal del Comunicador Asistido por Mirada (PIAD-528 - SENATI).

Ejecuta el motor ocular (MediaPipe + Ensamble Hibrido entrenado en Colab + Kalman)
y sirve la interfaz web moderna en http://127.0.0.1:8765 con WebSocket en tiempo real.

Uso:
    .\.venv\Scripts\python.exe app_comunicador_ocular.py
    .\.venv\Scripts\python.exe app_comunicador_ocular.py --sin-navegador --puerto 8765
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import re
import subprocess
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    import edge_tts
except ImportError:
    edge_tts = None  # type: ignore[assignment]

from core.motor_ocular import MODELS_DIR, PROJECT_ROOT, OcularEngine

WEB_DIR = PROJECT_ROOT / "web"
AUDIO_DIR = WEB_DIR / "audio"
JARVIS_VOICE = "es-ES-AlvaroNeural"
JARVIS_RATE = "-5%"
JARVIS_PITCH = "-7Hz"
engine: OcularEngine | None = None


class CalibrationPointPayload(BaseModel):
    x_norm: float | None = None
    y_norm: float | None = None


class SpeakPayload(BaseModel):
    text: str


class SmoothnessPayload(BaseModel):
    ema_alpha: float


class CameraEnhancePayload(BaseModel):
    enabled: bool


class CameraIndexPayload(BaseModel):
    camera_index: int


class PausedPayload(BaseModel):
    paused: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    cam_idx = int(os.environ.get("IRIS_CAMERA_INDEX", "0"))
    engine = OcularEngine(camera_index=cam_idx, models_dir=MODELS_DIR)
    engine.start()
    try:
        yield
    finally:
        if engine is not None:
            engine.stop()


app = FastAPI(title="Comunicador Asistido por Mirada - PIAD-528", lifespan=lifespan)


@app.middleware("http")
async def _no_cache_ui(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".css", ".js", ".html")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
if MODELS_DIR.exists():
    app.mount("/modelos", StaticFiles(directory=str(MODELS_DIR)), name="modelos")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
async def api_status():
    assert engine is not None
    return JSONResponse(engine.get_state())


@app.get("/api/metrics")
async def api_metrics():
    assert engine is not None
    return JSONResponse(engine.get_colab_metrics())


@app.get("/api/video_feed")
async def video_feed():
    """Stream MJPEG liviano de la camara para la vista previa de alineacion facial."""

    async def frame_generator():
        while True:
            if engine is not None:
                jpg = engine.get_preview_jpeg()
                if jpg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
            await asyncio.sleep(0.05)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/calibration/start")
async def calibration_start():
    assert engine is not None
    engine.start_calibration()
    return {"ok": True}


@app.post("/api/calibration/point")
async def calibration_point(payload: CalibrationPointPayload):
    assert engine is not None
    count = engine.set_calibration_point(payload.x_norm, payload.y_norm)
    return {"ok": True, "samples": count}


@app.post("/api/calibration/finish")
async def calibration_finish():
    assert engine is not None
    return engine.finish_calibration()


@app.post("/api/calibration/cancel")
async def calibration_cancel():
    assert engine is not None
    engine.cancel_calibration()
    return {"ok": True}


@app.post("/api/calibration/restore")
async def calibration_restore():
    assert engine is not None
    return engine.restore_colab_model()


@app.post("/api/calibration/clear")
async def calibration_clear():
    assert engine is not None
    return engine.clear_saved_calibration()


@app.post("/api/settings/smoothness")
async def settings_smoothness(payload: SmoothnessPayload):
    assert engine is not None
    val = engine.set_smoothness(payload.ema_alpha)
    return {"ok": True, "smoothness": val}


@app.post("/api/settings/camera_enhance")
async def settings_camera_enhance(payload: CameraEnhancePayload):
    assert engine is not None
    val = engine.set_camera_enhance(payload.enabled)
    return {"ok": True, "camera_enhance": val}


@app.post("/api/settings/camera")
async def settings_camera(payload: CameraIndexPayload):
    assert engine is not None
    return engine.switch_camera(payload.camera_index)


@app.post("/api/settings/paused")
async def settings_paused(payload: PausedPayload):
    assert engine is not None
    val = engine.set_paused(payload.paused)
    return {"ok": True, "paused": val}


@app.get("/api/tts")
async def api_tts(id: str = "", text: str = ""):
    """Sirve voz neuronal masculina estilo J.A.R.V.I.S. (cacheada offline en web/audio/)."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^a-z0-9_-]", "", id.lower())
    if safe_id:
        cached = AUDIO_DIR / f"{safe_id}.mp3"
        if cached.exists() and cached.stat().st_size > 1000:
            return FileResponse(cached, media_type="audio/mpeg")

    clean = text.strip()[:180]
    if not clean:
        raise HTTPException(status_code=404, detail="Audio no encontrado")

    digest = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:12]
    dyn_path = AUDIO_DIR / f"dyn_{digest}.mp3"
    if dyn_path.exists() and dyn_path.stat().st_size > 1000:
        return FileResponse(dyn_path, media_type="audio/mpeg")

    if edge_tts is None:
        raise HTTPException(status_code=503, detail="edge-tts no instalado")

    try:
        comm = edge_tts.Communicate(clean, voice=JARVIS_VOICE, rate=JARVIS_RATE, pitch=JARVIS_PITCH)
        await comm.save(str(dyn_path))
        return FileResponse(dyn_path, media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"TTS no disponible: {exc}") from exc


@app.websocket("/ws/gaze")
async def ws_gaze(websocket: WebSocket):
    """Envia coordenadas oculares suavizadas en tiempo real (~30 Hz) al navegador."""
    await websocket.accept()
    try:
        while True:
            if engine is not None:
                await websocket.send_json(engine.get_state())
            await asyncio.sleep(1.0 / 30.0)
    except WebSocketDisconnect:
        return
    except Exception:
        return


def _open_browser_later(url: str) -> None:
    def _worker():
        import time

        time.sleep(1.4)
        # Intenta abrir en modo ventana limpia (--app) con Edge/Chrome en Windows
        for exe in (
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        ):
            if Path(exe).exists():
                subprocess.Popen([exe, f"--app={url}", "--start-maximized"])
                return
        webbrowser.open(url)

    threading.Thread(target=_worker, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description="Comunicador Asistido por Mirada (PIAD-528)")
    parser.add_argument("--puerto", type=int, default=8765, help="Puerto local del servidor (default: 8765)")
    parser.add_argument("--camara", type=int, default=0, help="Indice de camara web (default: 0)")
    parser.add_argument("--sin-navegador", action="store_true", help="Inicia el servidor sin abrir el navegador automaticamente")
    args = parser.parse_args()

    os.environ["IRIS_CAMERA_INDEX"] = str(args.camara)
    url = f"http://127.0.0.1:{args.puerto}"
    colab_label = "Ensamble Hibrido Colab"
    metrics_file = MODELS_DIR / "metricas_entrenamiento.json"
    if metrics_file.exists():
        try:
            import json as _json

            m = _json.loads(metrics_file.read_text(encoding="utf-8"))
            r2 = m.get("best_model", {}).get("r2_promedio")
            if isinstance(r2, (int, float)):
                colab_label = f"Ensamble Hibrido Colab (R2 = {r2:.4f})"
        except Exception:
            pass
    print("=" * 64)
    print("  COMUNICADOR ASISTIDO POR MIRADA - SENATI PIAD-528")
    print("=" * 64)
    print(f"  Interfaz activa en : {url}")
    print(f"  Modelo por defecto : {colab_label}")
    print("  Atajos en interfaz : [F11] Pantalla completa | [C] Calibrar 20s")
    print("                       [H] Mapa de calor | [Tab] Cambiar tablero")
    print("                       [Espacio] Pausar  | [T] Probar con mouse")
    print("  Presiona Ctrl+C aqui para cerrar el servidor.")
    print("=" * 64)

    if not args.sin_navegador:
        _open_browser_later(url)

    uvicorn.run(app, host="127.0.0.1", port=args.puerto, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
